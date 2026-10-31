"""One immediate or hourly read-only health check; files are separate from training."""

import argparse
from datetime import datetime,timezone,timedelta
import fcntl
import json
import math
from pathlib import Path
import select
import shutil
import subprocess
import time

from llmcosolver.supervised_sft import atomic_json


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def assess(pipeline,progress,previous,failures,free_gib,required_gib,now,probe):
    issues=[]
    if pipeline.get("status")=="blocked": issues.append("pipeline blocked")
    if failures: issues.append("recorded runtime failure")
    if free_gib<required_gib: issues.append("shared disk below reserve")
    timestamp=progress.get("time",progress.get("updated_at",pipeline.get("started_at",now)))
    if pipeline.get("status")=="running" and now-timestamp>5400:
        issues.append("no published progress for90minutes")
    metrics=progress.get("metrics",{})
    if any(isinstance(v,(float,int)) and not math.isfinite(v) for v in metrics.values()):
        issues.append("nonfinite metric")
    if pipeline.get("stage")=="rl" and metrics.get("roots/strict_jammed_fraction",1)!=1:
        issues.append("training root is not strict jammed")
    updates=[metrics.get(f"update{i}/policy_tokens",0) for i in range(3)]
    if pipeline.get("stage")=="rl" and updates[2]: issues.append("teacher update contains policy tokens")
    if pipeline.get("stage")=="sft" and metrics.get("train/policy_tokens",0):
        issues.append("SFT contains policy tokens")
    details={"stage":pipeline.get("stage"),"step":progress.get("step",progress.get("round")),
             "published_progress_age_seconds":round(now-timestamp,1),
             "last_probe_round":probe.get("policy_completed_round"),"issues":issues}
    if previous and previous.get("health",{}).get("stage")==details["stage"]:
        prior=previous["health"].get("step")
        details["step_delta"]=details["step"]-prior if isinstance(details["step"],int) and isinstance(prior,int) else None
    return {**details,"status":"attention" if issues else "healthy"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--loop",action="store_true")
    args=parser.parse_args()
    root=args.root.resolve();monitor=root/"monitor";monitor.mkdir(exist_ok=True)
    cfg=load(root/"rl/config.json")
    with (monitor/"owner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            previous=load(monitor/"latest.json")
            due=min((previous.get("checked_at",time.time())+3600),cfg["deadline"]-30) if args.wait else time.time()
            atomic_json(monitor/"schedule.json",dict(status="waiting",due_at=due,
                due_local=datetime.fromtimestamp(due,timezone(timedelta(hours=8))).isoformat(),interval_seconds=3600))
            while time.time()<due:
                if (root/"STOP_MONITOR").exists():return
                select.select([],[],[],min(60,due-time.time()))
            pipeline=load(root/"pipeline_state.json")
            stage=pipeline.get("stage","sft")
            progress=load(root/stage/"progress.json")
            failures={str(p.relative_to(root)):load(p) for s in ("sft","rl") for p in (root/s).glob("failure_*.json")}
            probe=load(root/"rl/probes/latest.json")
            free=shutil.disk_usage(root).free/2**30
            report=dict(checked_at=time.time(),checked_local=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                        pipeline=pipeline,sft=load(root/"sft/progress.json"),rl=load(root/"rl/progress.json"),
                        sft_finished=load(root/"sft/finished.json"),rl_finished=load(root/"rl/finished.json"),
                        checkpoint=load(root/"rl/checkpoint.json"),probe=probe,failures=failures,shared_free_gib=free,
                        tracking={s:load(root/s/"wandb_run.json") for s in ("sft","rl")})
            commands={"allocation":["squeue","-j",str(cfg["nodes"][0]["jobid"]),"-o","%.18i %.10T %.12L %.16N %b"],
                      "gpus":["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"]}
            for name,command in commands.items():
                try:
                    result=subprocess.run(command,capture_output=True,text=True,timeout=30)
                    report[name]={"returncode":result.returncode,"stdout":result.stdout,"stderr":result.stderr}
                except subprocess.TimeoutExpired: report[name]={"error":"timeout"}
            report["health"]=assess(pipeline,progress,previous,failures,free,cfg["free_gib"],report["checked_at"],probe)
            for name in (f"check_{int(report['checked_at'])}.json","latest.json"):
                atomic_json(monitor/name,report)
            print(json.dumps(report,indent=2),flush=True)
            if not args.loop or time.time()>=cfg["deadline"]-30 or (root/"STOP_MONITOR").exists():
                atomic_json(monitor/"schedule.json",dict(status="completed",checked_at=report["checked_at"]))
                return
            args.wait=True


if __name__=="__main__":main()
