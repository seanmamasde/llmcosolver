"""Resource-bounded round-robin execution of persistent exact collection jobs."""

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from functools import partial
from pathlib import Path

from extremal import get_problem
from census import read_json, save_json
from pools import prepare
from process_lifecycle import parent_death_signal

ROOT = Path(__file__).resolve().parent
TERMINAL = {"complete", "capped", "failed"}


def jobs_for(config):
    jobs = []
    for group in config.get("equiangular", []):
        name = group["alpha"].replace("/", "_").replace("(", "").replace(")", "")
        for dimension in group["dimensions"]:
            jobs.append({"id": f"eq_d{dimension:03d}_a{name}", "kind": "equiangular",
                         "dimension": dimension, "alpha": group["alpha"]})
    for case in config.get("kissing", []):
        group = f"kn_d{case['dimension']:03d}_{case['pool']}_c{case['copies']}"
        spec = {**case, "group": group}
        # A separate maximum pass does not block enumeration at the chosen target.
        jobs.append({**spec, "id": f"{group}/maximum", "kind": "maximum"})
        for shard in range(case["shards"]):
            jobs.append({**spec, "id": f"{group}/target_{shard}", "kind": "target", "shard": shard})
        jobs.append({**spec, "id": f"{group}/classification", "kind": "classification"})
    if len({j["id"] for j in jobs}) != len(jobs) or not jobs:
        raise ValueError("grid contains duplicate IDs or no jobs")
    for case in config.get("kissing", []):
        upper = get_problem("kissing_number", dimension=case["dimension"]).reference.upper
        if case["target"] < 1 or case["shards"] < 1 or (upper is not None and case["target"] > upper):
            raise ValueError("invalid target cardinality or shard count")
    return jobs


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    owner = (args.out / "owner.lock").open("a")
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read_json(args.config)
    jobs = jobs_for(config)
    path = args.out / "run.json"
    if path.exists():
        if not args.resume:
            raise ValueError("existing run requires --resume")
        state = read_json(path)
        if state["config"] != config or state["format"] != 1:
            raise ValueError("run configuration differs")
        if args.extend_hours:
            state["deadline"] = max(time.time(), state["deadline"])+3600*args.extend_hours
    else:
        state = {"format": 1, "config": config, "started": time.time(),
                 "deadline": time.time()+3600*args.hours,
                 "jobs": {j["id"]: {"state": "pending", "pulses": 0} for j in jobs}}
    state.update(pid=os.getpid(), slots=args.slots, slice_seconds=args.slice_seconds,
                 free_gib=args.free_gib, database_gib=args.database_gib,
                 output_gib=args.output_gib, reason="running")
    for value in state["jobs"].values():
        if value["state"] == "running":
            value["state"] = "pending"
    queue = deque(j for j in jobs if state["jobs"][j["id"]]["state"] not in TERMINAL)
    active = {}
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def checkpoint():
        state["updated"] = time.time()
        state["active"] = {name: value[0].pid for name, value in active.items()}
        state["storage_free_gib"] = shutil.disk_usage(args.out).free / 2**30
        save_json(path, state)

    def search_finished(group):
        return all(state["jobs"][j["id"]]["state"] in TERMINAL
                   for j in jobs if j.get("group") == group and j["kind"] != "classification")

    def launch(job):
        output = args.out / job["id"]
        output.mkdir(parents=True, exist_ok=True)
        entry = state["jobs"][job["id"]]
        lock_path = (args.out / job["group"] / "collect.lock" if job["kind"] == "classification"
                     else output / "owner.lock")
        with lock_path.open("a") as previous:
            try:
                fcntl.flock(previous, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                entry.update(state="pending", reason="waiting_for_previous_owner")
                queue.append(job)
                return
        seconds = min(args.slice_seconds, max(0.01, state["deadline"]-time.time()))
        if job["kind"] == "equiangular":
            command = [sys.executable, str(ROOT / "disk_census.py"), "--dimension", str(job["dimension"]),
                       "--alpha", job["alpha"], "--out", str(output), "--seconds", str(seconds),
                       "--free-gib", str(args.free_gib), "--database-gib", str(args.database_gib)]
            if (output / "frontier.sqlite").exists():
                command.append("--resume")
        else:
            group = args.out / job["group"]
            pool = prepare(group, job["dimension"], job["pool"], job["copies"])
            if job["kind"] == "maximum" and len(pool["warm_ids"]) == get_problem(
                    "kissing_number", dimension=job["dimension"]).reference.upper:
                entry.update(state="complete", reason="warm_start_attains_rigorous_global_upper_bound")
                return
            if job["kind"] == "classification":
                command = [sys.executable, str(ROOT / "pools.py"), "--out", str(group),
                           "--records", "1000000", "--seconds", str(seconds)]
            else:
                command = [str(ROOT / "native/build/clique_solver"), "--graph", str(group / "graph.bin"),
                           "--out", str(output), "--mode", job["kind"], "--target", str(job["target"]),
                           "--warm", str(group / "warm.txt"), "--seconds", str(seconds),
                           "--output-bytes", str(int(args.output_gib*2**30))]
                if job["kind"] == "target":
                    command += ["--shard", str(job["shard"]), "--shards", str(job["shards"])]
                if (output / "checkpoint.bin").exists():
                    command.append("--resume")
        log = (output / "process.log").open("a")
        environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   env=environment, start_new_session=True,
                                   preexec_fn=partial(parent_death_signal, os.getpid()))
        entry.update(state="running", command=command, pid=process.pid, started=time.time())
        active[job["id"]] = (process, log, job, time.monotonic())

    def finish(name, value, interrupted=False):
        process, log, job, launched = value
        code = process.wait()
        log.close()
        entry = state["jobs"][name]
        entry.update(returncode=code, pulses=entry["pulses"]+1, last_finished=time.time())
        if interrupted:
            entry.update(state="pending", reason="owner_stopped")
            return
        if code:
            entry.update(state="failed", reason="nonzero_exit")
            return
        if job["kind"] == "classification":
            summary = read_json(args.out / job["group"] / "summary.json")
            done = search_finished(job["group"]) and summary["classification_caught_up"]
            entry.update(state="complete" if done else "pending", reason="classified_durable_prefix")
        else:
            status = read_json(args.out / name / "status.json")
            complete = status["complete"]
            capped = status["stop_reason"] in {"output_limit", "database_limit", "disk_reserve", "order_limit"}
            entry.update(state="complete" if complete else "capped" if capped else "pending",
                         reason=status["stop_reason"], progress=status)
        if entry["state"] == "pending":
            queue.append(job)

    checkpoint()
    last_save = time.monotonic()
    try:
        while queue or active:
            if stopping or time.time() >= state["deadline"] or shutil.disk_usage(args.out).free < args.free_gib*2**30:
                state["reason"] = "signal" if stopping else "wall_time_limit" if time.time() >= state["deadline"] else "disk_reserve"
                break
            for name, value in list(active.items()):
                process, _, _, launched = value
                if process.poll() is not None:
                    finish(name, value)
                    del active[name]
                elif time.monotonic()-launched > args.slice_seconds+180:
                    # Terminate only this owned process group after its grace period.
                    os.killpg(process.pid, signal.SIGKILL)
                    finish(name, value)
                    state["jobs"][name]["reason"] = "pulse_watchdog"
                    del active[name]
            attempts = len(queue)
            while queue and attempts and len(active) < args.slots and not stopping and time.time() < state["deadline"]:
                attempts -= 1
                launch(queue.popleft())
                checkpoint()
            if time.monotonic()-last_save >= 5:
                checkpoint()
                last_save = time.monotonic()
            if active or queue:
                time.sleep(0.2)
        else:
            state["reason"] = "all_jobs_terminal"
    except BaseException as error:
        state.update(reason="owner_error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        for process, *_ in active.values():
            if process.poll() is None:
                process.terminate()
        grace = time.monotonic()+60
        for name, value in list(active.items()):
            process = value[0]
            try:
                process.wait(timeout=max(0.1, grace-time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            finish(name, value, interrupted=True)
            del active[name]
        checkpoint()
        owner.close()
    return int(any(value["state"] == "failed" for value in state["jobs"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "long_grid.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=72)
    parser.add_argument("--slots", type=int, default=28)
    parser.add_argument("--slice-seconds", type=float, default=300)
    parser.add_argument("--free-gib", type=float, default=100)
    parser.add_argument("--database-gib", type=float, default=16)
    parser.add_argument("--output-gib", type=float, default=2)
    parser.add_argument("--extend-hours", type=float, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.slots < 1 or not all(math.isfinite(x) and x > 0 for x in
                                (args.hours, args.slice_seconds, args.database_gib, args.output_gib)):
        parser.error("invalid limits")
    if not all(math.isfinite(x) and x >= 0 for x in (args.free_gib, args.extend_hours)):
        parser.error("invalid disk reserve or extension")
    args.out = args.out.resolve()
    if args.prepare_only:
        config = read_json(args.config)
        jobs = jobs_for(config)
        inventory = []
        for case in config.get("kissing", []):
            group = f"kn_d{case['dimension']:03d}_{case['pool']}_c{case['copies']}"
            pool = prepare(args.out / group, case["dimension"], case["pool"], case["copies"])
            inventory.append({**case, "candidate_count": pool["candidate_count"],
                              "warm_size": len(pool["warm_ids"])})
        save_json(args.out / "inventory.json", {"job_count": len(jobs), "pools": inventory})
        print(json.dumps({"job_count": len(jobs), "pools": inventory}, indent=2))
        return
    if args.detach:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "owner.log").open("a") as log:
            command = [sys.executable, str(Path(__file__).resolve()),
                       *(value for value in sys.argv[1:] if value != "--detach")]
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"owner_pid": process.pid, "out": str(args.out)}), flush=True)
        return
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
