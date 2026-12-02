"""Allocation-owned multi-node launcher; machine details stay in the run config."""

import argparse
import fcntl
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from functools import partial

from llmcosolver.ssset.eval.coverage import parent_death_signal
from llmcosolver.ssset.eval.refine import require_owner
from llmcosolver.supervised_sft import atomic_json


def terminate_child(child, timeout=90):
    """Reap the owned launcher even if its graceful shutdown times out."""
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--node-rank", type=int, required=True)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--step", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    node = cfg["nodes"][args.node_rank]
    out = Path(cfg["out"])
    suffix = f"node{args.node_rank}" + ("_smoke" if args.smoke else "")
    own = {**cfg, **node}
    if args.step:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if len(visible.split(",")) != cfg["gpus_per_node"]:
            raise RuntimeError("Slurm did not supply the requested GPUs")
        cache = Path(cfg["local_root"]) / f"node{args.node_rank}"
        cache.mkdir(parents=True, exist_ok=True)
        env = dict(PATH=str(Path(cfg["gpu_python"]).parent)+":/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
                   PYTHONPATH=cfg["project_root"]+":"+cfg["math_root"], CUDA_VISIBLE_DEVICES=visible,
                   CUDA_HOME="/usr/local/cuda", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED=str(cfg["seed"]),
                   WANDB_MODE="online", WANDB_DISABLE_GIT="true", WANDB_SAVE_CODE="false",
                   WANDB_CONSOLE="off", PYTHONDONTWRITEBYTECODE="1", NCCL_DEBUG="WARN",
                   NCCL_SOCKET_IFNAME=cfg["socket_interface"], GLOO_SOCKET_IFNAME=cfg["socket_interface"],
                   TORCH_NCCL_ASYNC_ERROR_HANDLING="1", EQL_RL_CONFIG=str(args.config.resolve()),
                   EQL_RL_SMOKE=str(int(args.smoke)), EQL_CPU_SITE=cfg["cpu_site"])
        for key, name in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache"), ("TORCH_HOME", "torch"),
                          ("TRITON_CACHE_DIR", "triton"), ("VLLM_CACHE_ROOT", "vllm"),
                          ("CUDA_CACHE_PATH", "cuda"), ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
            path = cache / name
            path.mkdir(exist_ok=True)
            env[key] = str(path)
        command = ["singularity", "exec", "--nv", "--cleanenv"]
        for path in cfg["binds"]:
            command += ["-B", path]
        for key, value in env.items():
            command += ["--env", f"{key}={value}"]
        command += [cfg["container"], cfg["gpu_python"], "-m", "torch.distributed.run",
                    f"--nnodes={len(cfg['nodes'])}", f"--nproc-per-node={cfg['gpus_per_node']}",
                    f"--node-rank={args.node_rank}", f"--master-addr={cfg['master_addr']}",
                    f"--master-port={cfg['master_port'] + int(args.smoke)}", "--max-restarts=0",
                     str(Path(cfg.get("runtime_entry", Path(__file__).with_name("rl_entry.py"))))]
        os.execvp(command[0], command)
    require_owner(own)
    extra = ["--smoke"] if args.smoke else []
    if args.bootstrap:
        with (out / f"owner_{suffix}.log").open("a") as handle:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--config",
                str(args.config.resolve()), "--node-rank", str(args.node_rank), *extra],
                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=cfg["project_root"])
        print(json.dumps(dict(pid=process.pid, node=args.node_rank, **node)), flush=True)
        return
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True
        (out / "STOP_RL").touch()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (out / f"owner_{suffix}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], text=True)
        if len(free.split()) != cfg["gpus_per_node"] or min(map(int, free.split())) < 90*1024:
            raise RuntimeError("allocated GPUs are not sufficiently idle")
        command = [cfg["host_python"], str(Path(__file__).resolve()), "--config", str(args.config.resolve()),
                   "--node-rank", str(args.node_rank), "--step", *extra]
        child_env = os.environ.copy()
        if node.get("launch", "srun") == "extern":
            # require_owner already checked the adopted allocation and all device cgroups.
            uuids = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).split()
            if len(uuids) != cfg["gpus_per_node"]:
                raise RuntimeError("extern allocation GPU count differs")
            child_env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        elif node.get("launch", "srun") == "srun":
            command = ["srun", "--overlap", f"--jobid={node['jobid']}", "-N1", "-n1", f"-c{cfg['cpus_per_node']}",
                       "--cpu-bind=none", "--kill-on-bad-exit=1", *command]
        else:
            raise ValueError("unknown allocation launch method")
        logger = logging.getLogger(suffix)
        logger.setLevel(logging.INFO)
        handler = RotatingFileHandler(out / f"launcher_{suffix}.log", maxBytes=8*2**20, backupCount=2)
        logger.addHandler(handler)
        child = subprocess.Popen(command, env=child_env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, preexec_fn=partial(parent_death_signal, os.getpid()))

        def drain():
            for line in child.stdout:
                logger.info(line.rstrip())

        pump = threading.Thread(target=drain, daemon=True)
        pump.start()
        started = time.time()
        state = dict(pid=os.getpid(), srun_pid=child.pid, started_at=started, node_rank=args.node_rank, **node)
        try:
            while child.poll() is None:
                state.update(status="running", updated_at=time.time(), stop_requested=stopped)
                atomic_json(out / f"owner_{suffix}.json", state)
                failures = [p.name for p in out.glob("failure_*.json")]
                if failures:
                    state["peer_failures"] = failures
                    state.update(status="terminating", updated_at=time.time())
                    atomic_json(out / f"owner_{suffix}.json", state)
                    terminate_child(child)
                    break
                # The trainer honors STOP_RL at round boundaries. Leave a final hard exit reserve.
                if time.time() >= cfg["deadline"]-120:
                    terminate_child(child)
                    break
                time.sleep(5)
            pump.join(timeout=10)
        except BaseException as error:
            state["error"] = repr(error)
            raise
        finally:
            try:
                terminate_child(child)
            finally:
                state.update(status="completed" if child.returncode == 0 and "error" not in state else "failed",
                             returncode=child.poll(), updated_at=time.time())
                atomic_json(out / f"owner_{suffix}.json", state)
                if state["status"] == "failed":
                    atomic_json(out / f"failure_{suffix}.json", state)
                handler.close()
        if child.returncode:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
