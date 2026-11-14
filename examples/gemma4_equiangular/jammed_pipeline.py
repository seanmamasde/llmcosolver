"""Allocation-owned fresh SFT then strict-jammed RL, with bounded recovery."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from llmcosolver.ssset.eval.refine import require_owner
from llmcosolver.supervised_sft import atomic_json


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def completed_sft(directory):
    finish=load(directory/"finished.json")
    if not finish.get("completed"):
        return None
    if finish["step"] != finish["planned_steps"]:
        raise ValueError("SFT completion count differs")
    adapter=directory/"adapter/adapter_model.safetensors"
    if not adapter.exists() or not (directory/"latest.pt").exists():
        raise ValueError("completed SFT lacks its adapter/checkpoint")
    with adapter.open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    return {"step":finish["step"],"adapter":str(adapter.parent),"adapter_sha256":sha}


def configure_rl(root):
    result=completed_sft(root/"sft")
    if result is None:
        raise ValueError("RL cannot start before completed SFT")
    cfg=load(root/"rl/config.json")
    if cfg.get("parent_checkpoint") or cfg.get("reference_model_path"):
        raise ValueError("fresh pipeline must not migrate previous RL weights")
    if cfg.get("sft_adapter_sha256") not in (None,result["adapter_sha256"]):
        raise ValueError("SFT output changed after RL was configured")
    cfg.update(sft_adapter=result["adapter"],sft_adapter_sha256=result["adapter_sha256"])
    atomic_json(root/"rl/config.json",cfg)
    atomic_json(root/"sft-to-rl.json",{**result,"fresh_rl_adapter":True,"fresh_adam":True,"configured_at":time.time()})
    return cfg


def launch_stage(cfg, config_path, log):
    processes = []
    for rank, node in enumerate(cfg["nodes"]):
        command = [cfg["host_python"], str(Path(__file__).with_name("run_rl.py")),
                   "--config", str(config_path), "--node-rank", str(rank)]
        if rank:
            command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                       node["compute_host"], shlex.join(command)]
        processes.append(subprocess.Popen(command, cwd=cfg["project_root"], stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT))
    failed = False
    while any(p.poll() is None for p in processes):
        if not failed and any(p.poll() not in (None, 0) for p in processes):
            failed = True
            atomic_json(Path(cfg["out"])/"failure_pipeline.json", dict(time=time.time(),
                reason="node launcher failed", returncodes=[p.poll() for p in processes]))
        time.sleep(1)
    return int(any(p.returncode for p in processes))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    first=load(root/("rl" if (root/"rl/latest.pt").exists() else "sft")/"config.json")
    require_owner({**first,**first["nodes"][0]})
    with (root/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evidence=load(root/"data_preflight.json")
        if not evidence.get("all_roots_exact_jammed") or not evidence.get("all_action_hashes_match"):
            raise ValueError("pipeline requires the reviewed dataset preflight")
        for stage in ("sft","rl"):
            directory=root/stage
            cfg=load(directory/"config.json")
            if stage=="sft" and completed_sft(directory):
                continue
            if stage=="rl":
                cfg=configure_rl(root)
            no_progress=0
            for attempt in range(1,1000):
                if (root/"STOP_PIPELINE").exists() or time.time()>=cfg["deadline"]-cfg["shutdown_margin"]:
                    atomic_json(root/"pipeline_state.json",dict(pid=os.getpid(),stage=stage,status="stopped",time=time.time()))
                    return
                if stage=="sft" and (directory/"latest.pt").exists():
                    cfg["resume"]=str(directory/"latest.pt")
                    atomic_json(directory/"config.json",cfg)
                before=load(directory/"progress.json").get("step" if stage=="sft" else "round",0)
                state=dict(pid=os.getpid(),jobid=cfg["nodes"][0]["jobid"],stage=stage,attempt=attempt,
                           status="running",started_at=time.time(),before=before)
                atomic_json(root/"pipeline_state.json",state)
                with (root/f"{stage}_pipeline.log").open("a") as log:
                    returncode=launch_stage(cfg,directory/"config.json",log)
                finish=load(directory/"finished.json")
                after=load(directory/"progress.json").get("step" if stage=="sft" else "round",before)
                state.update(returncode=returncode,after=after,updated_at=time.time())
                atomic_json(root/"pipeline_state.json",state)
                if stage=="sft" and returncode==0 and completed_sft(directory):
                    break
                if stage=="rl" and returncode==0 and finish.get("reason") in ("requested_stop","allocation_deadline","round_limit"):
                    atomic_json(root/"pipeline_state.json",{**state,"status":"finished","result":finish})
                    return
                if (root/"STOP_PIPELINE").exists() or (directory/("STOP_SFT" if stage=="sft" else "STOP_RL")).exists():
                    atomic_json(root/"pipeline_state.json",{**state,"status":"stopped"});return
                if time.time()>=cfg["deadline"]-cfg["shutdown_margin"]:
                    atomic_json(root/"pipeline_state.json",{**state,"status":"allocation_deadline"});return
                free=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
                no_progress=no_progress+1 if after<=before else 0
                if min(map(int,free.split()))<90*1024 or no_progress>=2 or finish.get("reason") in ("shared_disk_reserve","local_disk_reserve","run_size_cap"):
                    atomic_json(root/"pipeline_state.json",{**state,"status":"blocked","reason":"residual CUDA processes, resource limit, or repeated no-progress exit"});return
                archive=directory/"attempts"/str(time.time_ns());archive.mkdir(parents=True)
                for p in directory.glob("failure_*.json"):
                    p.replace(archive/p.name)
                time.sleep(10)


if __name__=="__main__":main()
