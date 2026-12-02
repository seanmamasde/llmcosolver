"""Thin allocation-owned launcher for the supervised EQL experiment."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from llmcosolver.ssset.eval.coverage import parent_death_signal
from llmcosolver.ssset.eval.refine import require_owner
from llmcosolver.supervised_sft import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--step", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg["out"])
    if args.step:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if len(visible.split(",")) != cfg["world_size"]:
            raise RuntimeError("Slurm did not provide the requested GPUs")
        env = dict(PATH=str(Path(cfg["gpu_python"]).parent)+":/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
                   PYTHONPATH=cfg["project_root"]+":"+cfg["math_root"], CUDA_VISIBLE_DEVICES=visible,
                   CUDA_HOME="/usr/local/cuda", EQL_SFT_CONFIG=str(args.config.resolve()),
                   HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="1", WANDB_MODE="online", WANDB_DISABLE_GIT="true",
                   WANDB_SAVE_CODE="false", PYTHONHASHSEED=str(cfg["seed"]))
        command = ["singularity", "exec", "--nv", "--cleanenv"]
        for path in cfg["binds"]:
            command += ["-B", path]
        for key, value in env.items():
            command += ["--env", f"{key}={value}"]
        command += [cfg["container"], cfg["gpu_python"], "-m", "torch.distributed.run", "--standalone",
                    f"--nproc_per_node={cfg['world_size']}", str(out / "runtime_entry.py")]
        os.execvp(command[0], command)
    require_owner(cfg)
    if args.bootstrap:
        with (out / "owner.log").open("a") as handle:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--config", str(args.config.resolve())],
                                       stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True, cwd=cfg["project_root"])
        print(json.dumps(dict(pid=process.pid, jobid=cfg["jobid"], host=cfg["compute_host"])), flush=True)
        return
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (out / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        if len(free.split()) != cfg["world_size"] or min(map(int, free.split())) < 90*1024:
            raise RuntimeError("allocated GPUs do not have sufficient free memory")
        command = ["srun", "--overlap", f"--jobid={cfg['jobid']}", "-N1", "-n1", f"-c{cfg['cpus']}",
                   "--cpu-bind=none", "--kill-on-bad-exit=1", cfg["host_python"], str(Path(__file__).resolve()),
                   "--config", str(args.config.resolve()), "--step"]
        state = dict(pid=os.getpid(), jobid=cfg["jobid"], host=cfg["compute_host"], status="starting", started_at=time.time())
        with (out / "launcher.log").open("a") as handle:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                     preexec_fn=partial(parent_death_signal, os.getpid()))
            try:
                while child.poll() is None:
                    state.update(status="running", srun_pid=child.pid, updated_at=time.time())
                    atomic_json(out / "owner_state.json", state)
                    if stopping:
                        child.terminate()
                        child.wait(timeout=180)
                        break
                    time.sleep(5)
                state.update(status="completed" if child.returncode == 0 else "failed", returncode=child.returncode,
                             updated_at=time.time())
                atomic_json(out / "owner_state.json", state)
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=120)


if __name__ == "__main__":
    main()
