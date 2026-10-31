"""Allocation-owned continuation supervisor for the strict jammed experiment."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from llmcosolver.ssset.eval.refine import require_owner
from llmcosolver.supervised_sft import atomic_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    require_owner({**cfg,**cfg["nodes"][0]})
    out=Path(cfg["out"])
    with (out/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stalled=0
        for attempt in range(1,1000):
            if (out/"STOP_RL").exists() or time.time()>=cfg["deadline"]-cfg["shutdown_margin"]:return
            progress=out/"checkpoint.json"
            before=json.loads(progress.read_text())["round"] if progress.exists() else cfg["parent_round"]
            atomic_json(out/"supervisor.json",dict(attempt=attempt,status="running",started_at=time.time(),parent_round=before))
            with (out/"supervisor.log").open("a") as log:
                result=subprocess.run([cfg["host_python"],str(Path(__file__).with_name("run_rl.py")),
                                       "--config",str(args.config.resolve()),"--node-rank","0"],
                                      cwd=cfg["project_root"],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            finish=out/"finished.json"
            final=json.loads(finish.read_text()) if finish.exists() else {}
            if result.returncode==0 and final.get("reason") in ("allocation_deadline","requested_stop","round_limit"):
                atomic_json(out/"supervisor.json",dict(attempt=attempt,status="finished",result=final));return
            after=json.loads(progress.read_text())["round"] if progress.exists() else before
            stalled=stalled+1 if after<=before else 0
            processes=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
            if processes.strip() or stalled>=2:
                atomic_json(out/"supervisor.json",dict(attempt=attempt,status="blocked",reason="remaining CUDA processes or repeated exit without progress",returncode=result.returncode));return
            archive=out/"attempts"/str(time.time_ns());archive.mkdir(parents=True)
            for p in out.glob("failure_*.json"):p.replace(archive/p.name)
            time.sleep(10)


if __name__=="__main__":main()
