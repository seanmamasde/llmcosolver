"""Allocation-owned sequential predecessor/target refinements and HF publication."""

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .results import atomic_json, export, load_bank, merge_stage, unmet


def require_owner(config):
    if socket.gethostname().split(".")[0] != config["compute_host"]:
        raise RuntimeError("refinement owner must run on the allocated compute node")
    paths = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        paths.update({name: path.split("/") for name in controllers.split(",")})
    for name in ("freezer", "cpuset", "devices"):
        if f"job_{config['jobid']}" not in paths.get(name, ()) or "step_extern" not in paths[name]:
            raise RuntimeError("owner is not adopted into the allocation extern step")


def stage_plan(goals):
    return [dict(goal=goal, n=n, seed_n=n-1, role=role)
            for goal in goals for n, role in ((goal-1, "predecessor"), (goal, "target"))]


def run(config_path, bootstrap=False):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text())
    out = Path(cfg["out"])
    require_owner(cfg)
    if bootstrap:
        with (out / "owner.log").open("a") as handle:
            process = subprocess.Popen(
                [sys.executable, "-m", "llmcosolver.ssset.eval.refine", "--config", str(config_path)],
                stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=cfg["project_root"],
            )
        print(json.dumps(dict(pid=process.pid, host=cfg["compute_host"], jobid=cfg["jobid"])), flush=True)
        return
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    lock = (out / "owner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = out / "state.json"
    identity = {k: cfg[k] for k in ("model", "adapter", "checkpoint", "primary_goals", "seconds_per_n", "seed")}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["identity"] != identity:
            raise ValueError("resume identity differs")
    else:
        state = dict(identity=identity, stages=stage_plan(cfg["primary_goals"]), completed=[],
                     attempts={}, generation=0, published_generation=-1, started_at=time.time())
    state.update(pid=os.getpid(), jobid=cfg["jobid"], host=cfg["compute_host"],
                 deadline=cfg["deadline"], status="starting")
    archive = out / "eval_results"
    metadata = json.loads((archive / "summary.json").read_text())
    bank = load_bank(archive / "best_sets.json")
    state["generation"] = metadata["generation"]
    publisher = None
    publish_handle = None
    published_attempt = None
    next_publish = 0
    child = None

    def save():
        state.update(updated_at=time.time(), unmet=unmet(bank))
        atomic_json(state_path, state)

    def publishing():
        nonlocal publisher, publish_handle, next_publish, published_attempt
        if publisher is not None and publisher.poll() is not None:
            code = publisher.wait()
            publish_handle.close()
            state["last_publish_returncode"] = code
            if not code:
                state["published_generation"] = published_attempt
            publisher = None
            next_publish = time.time() + 120
        if (publisher is None and time.time() >= next_publish
                and state["published_generation"] < state["generation"]):
            published_attempt = state["generation"]
            publish_handle = (out / "publish.log").open("a")
            command = [cfg["host_python"], "-m", "llmcosolver.ssset.eval.results", "publish",
                       "--out", str(archive), "--repo", cfg["hf_repo"],
                       "--message", f"Update checkpoint 910 refinement generation {published_attempt}"]
            environment = dict(os.environ)
            auth_home = json.loads(config_path.read_text()).get("hf_home")
            if auth_home:
                environment["HF_HOME"] = auth_home
            publisher = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=publish_handle,
                                         stderr=subprocess.STDOUT, env=environment)
            state["publisher_pid"] = publisher.pid

    def wait_publisher():
        if publisher is not None:
            try:
                publisher.wait(timeout=180)
            except subprocess.TimeoutExpired:
                publisher.terminate()
                publisher.wait(timeout=30)
            publishing()

    try:
        save()
        for index, stage in enumerate(state["stages"]):
            if index in state["completed"]:
                continue
            if any(update["stage"] == index for update in metadata.get("stage_updates", [])):
                state["completed"].append(index)
                save()
                continue
            require_owner(cfg)
            if stopping or (out / "STOP_REFINE").exists():
                state["status"] = "stopped_at_boundary"
                break
            n = stage["n"]
            stage_dir = out / "stages" / f"{index:02d}_goal{stage['goal']}_n{n}"
            stage_dir.mkdir(parents=True, exist_ok=True)
            result_path = stage_dir / "shared" / f"n_{n}.json"
            if not result_path.exists():
                required = cfg["seconds_per_n"] * (2 if stage["role"] == "predecessor" else 1)
                if time.time() + required + cfg.get("startup_reserve", 1800) >= cfg["deadline"]:
                    state["status"] = "needs_more_allocation"
                    break
                processes = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
                ).strip()
                if processes:
                    raise RuntimeError("GPU processes are present before the next owned stage")
                seed_path = stage_dir / "initial_seed.json"
                atomic_json(seed_path, dict(n=stage["seed_n"], sets=bank[stage["seed_n"]]))
                attempt = state["attempts"].get(str(index), 0) + 1
                state["attempts"][str(index)] = attempt
                command = ["srun", "--overlap", f"--jobid={cfg['jobid']}", "-N1", "-n1", "-c32",
                           "--cpu-bind=none", "--kill-on-bad-exit=1", cfg["host_python"],
                           "-m", "llmcosolver.ssset.eval.refine", "--launch-stage",
                           "--config", str(config_path), "--stage-dir", str(stage_dir),
                           "--seeds", str(seed_path), "--target", str(n), "--attempt", str(attempt),
                           "--stage-seed", str(cfg["seed"] + index*100003 + (attempt-1)*10000019)]
                with (stage_dir / "launcher.log").open("a") as log:
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT)
                    state.update(status="stage_running", current_stage=index, current=stage,
                                 srun_pid=child.pid, command=command, stage_started_at=time.time())
                    save()
                    while child.poll() is None:
                        publishing()
                        save()
                        if stopping:
                            child.terminate()
                            child.wait(timeout=120)
                            state["status"] = "interrupted"
                            return
                        time.sleep(5)
                    code = child.wait()
                    child = None
                if code or not result_path.exists():
                    raise RuntimeError(f"stage {index} ended without a full result (returncode={code})")
            result = json.loads(result_path.read_text())
            if not result["full_window_completed"] or result["seconds_per_n"] < cfg["seconds_per_n"]-0.01:
                raise RuntimeError("a partial window cannot complete a refinement stage")
            wait_publisher()
            changes = merge_stage(bank, n, result["sets"], propagate=True)
            state["generation"] += 1
            metadata["generation"] = state["generation"]
            metadata.setdefault("stage_updates", []).append(
                dict(stage=index, goal=stage["goal"], n=n, source_n=stage["seed_n"],
                     checkpoint=cfg["checkpoint"], seconds=result["seconds_per_n"],
                     seed=cfg["seed"]+index*100003+(state["attempts"].get(str(index), 1)-1)*10000019,
                     full_window_completed=True, changes=changes, completed_at=result["completed_at"]))
            export(bank, archive, {k: metadata[k] for k in ("sources", "generation", "stage_updates")})
            state["completed"].append(index)
            state["status"] = "stage_completed"
            save()
            publishing()
            if index == len(state["stages"])-1 and cfg.get("followup_if_time", False):
                attempted = {s["goal"] for s in state["stages"]}
                remaining = [n for n in unmet(bank) if n not in attempted]
                if remaining and time.time()+2*cfg["seconds_per_n"]+cfg.get("startup_reserve", 1800)<cfg["deadline"]:
                    state["stages"].extend(stage_plan(remaining[:1]))
                    save()
        else:
            state["status"] = "primary_plan_completed" if unmet(bank) else "all_targets_optimal"
        while state["published_generation"] < state["generation"] and time.time() < cfg["deadline"]-300:
            publishing()
            save()
            if stopping:
                break
            time.sleep(5)
        save()
    except BaseException as error:
        state.update(status="owner_error", error=f"{type(error).__name__}: {error}")
        save()
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=120)
        wait_publisher()
        save()
        lock.close()


def launch_stage(args):
    cfg = json.loads(args.config.read_text())
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    shards = cfg.get("shards", 8)
    if not visible or len(visible.split(",")) != shards:
        raise RuntimeError(f"Slurm must supply {shards} visible GPUs")
    environment = {
        "PATH": str(Path(cfg["gpu_python"]).parent)+":/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": cfg["project_root"]+":"+cfg["math_root"],
        "CUDA_VISIBLE_DEVICES": visible, "CUDA_HOME": "/usr/local/cuda",
        "GEMMA_REFINE_CONFIG": str(args.config.resolve()),
        "SSSET_EVAL_CACHE_DIR": str(cfg.get("cache_root", Path(cfg["out"]) / "cache")),
        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
        "NCCL_CUMEM_ENABLE": "0", "NCCL_NVLS_ENABLE": "0",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "SSSET_VLLM_PORT_BASE": "51000",
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
    }
    for key, name in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("VLLM_CACHE_ROOT", "vllm"), ("TMPDIR", "tmp"),
                      ("XDG_CACHE_HOME", "xdg"), ("TORCH_HOME", "torch"), ("CUDA_CACHE_PATH", "cuda")):
        directory = Path(cfg.get("cache_root", Path(cfg["out"]) / "cache")) / "launcher" / name
        directory.mkdir(parents=True, exist_ok=True)
        environment[key] = str(directory)
    command = ["singularity", "exec", "--nv", "--cleanenv"]
    for path in cfg["binds"]:
        command += ["-B", path]
    if cfg.get('launch') == 'extern':
        from .extern import memory_limit_file
        # Singularity does not mount the host memory controller in this image.
        limit = Path(environment['TMPDIR']) / 'allocation-memory-bytes'
        command += ['-B', f"{memory_limit_file(cfg['jobid'])}:{limit}:ro"]
        environment['SSSET_MEMORY_LIMIT_FILE'] = str(limit)
    for name, value in environment.items():
        command += ["--env", f"{name}={value}"]
    command += [cfg["container"], cfg["gpu_python"], "-m", "torch.distributed.run", "--standalone",
                f"--nproc_per_node={shards}", str(Path(cfg["out"])/"runtime_entry.py")]
    if cfg.get("workflow") in ("root_coverage", "timed_coverage"):
        command += ["--config", str(args.config.resolve()), "--worker"]
    else:
        command += ["--model", cfg["model"], "--adapter", cfg["adapter"], "--checkpoint", str(cfg["checkpoint"]),
                    "--seeds", str(args.seeds), "--output", str(args.stage_dir), "--targets", str(args.target),
                    "--seconds-per-n", str(cfg["seconds_per_n"]), "--deadline", str(cfg["deadline"]),
                    "--session", f"attempt{args.attempt}", "--seed", str(args.stage_seed)]
    os.execvp(command[0], command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--launch-stage", action="store_true")
    parser.add_argument("--stage-dir", type=Path)
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--target", type=int)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--stage-seed", type=int)
    args = parser.parse_args()
    if args.launch_stage:
        launch_stage(args)
    else:
        run(args.config, args.bootstrap)


if __name__ == "__main__":
    main()
