"""Continue existing exact searches and bounded higher-dimensional repair indefinitely."""

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import zlib
from collections import Counter
from functools import partial
from pathlib import Path

from extremal import get_problem

from census import read_json, save_json
from pools import class_database_bytes, prepare
from process_lifecycle import parent_death_signal
from seed_search import prepare_seeds
from warm_start import refresh_warm

ROOT = Path(__file__).resolve().parent
TERMINAL = {"complete", "capped", "superseded", "failed"}
SMALL_WRITERS = {"maximum", "blocks", "lines"}
JOB_KINDS = {"maximum", "target", "classification", "blocks", "lines", "equiangular", "merge"}


def acquire(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def resource_snapshot(path):
    available = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1])/1024**2
            break
    return {"free_gib": shutil.disk_usage(path).free/2**30, "available_memory_gib": available}


def recover_classifier(directory):
    """Normal SQLite recovery after an old/forcibly killed DELETE-journal writer."""
    journal = directory / "classes.sqlite-journal"
    if journal.exists() and journal.stat().st_size:
        lock = acquire(directory / "collect.lock")
        try:
            db = sqlite3.connect(f"file:{directory / 'classes.sqlite'}?mode=rw", uri=True)
            try:
                db.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            finally:
                db.close()
        finally:
            lock.close()


def apply_control(out, state, active):
    """Pause selected job kinds cooperatively; checkpoints remain resumable."""
    path = Path(out) / "control.json"
    control = read_json(path) if path.exists() else {}
    if set(control) - {"paused_kinds", "reason"}:
        raise ValueError("unknown continuous-run control keys")
    paused = control.get("paused_kinds", [])
    if not isinstance(paused, list) or any(kind not in JOB_KINDS for kind in paused):
        raise ValueError("invalid paused job kinds")
    state["paused_kinds"] = sorted(set(paused))
    for name, entry in state["jobs"].items():
        if entry["spec"]["kind"] in paused:
            if name in active:
                entry["pause_requested"] = True
                if active[name][0].poll() is None:
                    active[name][0].terminate()
            elif entry["state"] not in TERMINAL:
                entry.update(state="paused", reason=control.get("reason", "operator_paused"))
        elif entry["state"] == "paused":
            entry.update(state="pending", next_due=0, reason="operator_resumed")


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    locks = [acquire(args.out / "owner.lock")]
    for source in args.source:
        if source.resolve() == args.out.resolve():
            raise ValueError("continuation controller needs a separate output directory")
        locks.append(acquire(source / "owner.lock"))
    path = args.out / "run.json"
    config = read_json(args.config)
    identity = {"config": config, "sources": list(map(str, args.source)),
                "primary": list(map(str, args.primary)), "seed_sources": list(map(str, args.seed_source))}
    if path.exists():
        if not args.resume:
            raise ValueError("existing continuous run requires --resume")
        state = read_json(path)
        if state["identity"] != identity:
            raise ValueError("continuous run configuration/source identity differs")
    else:
        state = {"format": "continuous-geometry-v1", "identity": identity, "started": time.time(),
                 "jobs": {}, "pools": {}, "sessions": []}
    state["sessions"].append({"started": time.time(), "pid": os.getpid()})
    state.update(pid=os.getpid(), reason="preparing", slots=args.slots,
                 deadline=time.time()+args.hours*3600 if args.hours else None)
    active, pools = {}, {}
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    for entry in state["jobs"].values():
        if entry["state"] == "running" or args.retry_failed and entry["state"] == "failed":
            entry.update(state="pending", next_due=0)

    def checkpoint():
        state.update(updated=time.time(), active={k: v[0].pid for k, v in active.items()},
                     resources=resource_snapshot(args.out))
        save_json(path, state)

    def add(name, kind, out, **spec):
        job = {"kind": kind, "out": str(out), **spec}
        if name in state["jobs"]:
            if state["jobs"][name]["spec"] != job:
                raise ValueError(f"existing job identity changed: {name}")
        else:
            state["jobs"][name] = {"spec": job, "state": "pending", "pulses": 0, "next_due": 0}

    def register_pool(prefix, directory, case):
        pool = prepare(directory, case["dimension"], case["pool"], case["copies"], max_candidates=16384)
        recover_classifier(directory)
        pool = refresh_warm(directory)
        pools[prefix] = {"directory": directory, "case": case, "best": len(pool["warm_ids"])}
        if prefix not in state["pools"]:
            db = directory / "classes.sqlite"
            state["pools"][prefix] = {"directory": str(directory), "initial_class_bytes": class_database_bytes(directory)}
        add(prefix+"/maximum", "maximum", directory / "maximum", group=prefix, target=case.get("target", 1))
        add(prefix+"/classification", "classification", directory / "classification", group=prefix)
        if case["pool"] == "norm4" and case["dimension"] >= 7:
            add(prefix+"/blocks", "blocks", directory / "searches/blocks", group=prefix)
        checkpoint()

    def merge_command():
        command = [sys.executable, str(ROOT / "merge_collection.py"), "--out", str(args.out / "joined"),
                   "--seeds", str(args.out / "seeds.json")]
        for source in [*args.source, args.out]:
            command += ["--source", str(source)]
        for source in args.primary:
            command += ["--primary", str(source)]
        return command

    def discover():
        for name, group in pools.items():
            directory = group["directory"]
            pool = refresh_warm(directory)
            best = len(pool["warm_ids"])
            group["best"] = best
            state["pools"][name]["best_size"] = best
            maximum = state["jobs"][name+"/maximum"]
            status_path = directory / "maximum/status.json"
            status = read_json(status_path) if status_path.exists() else None
            upper = get_problem("kissing_number", dimension=pool["search_parameters"]["dimension"]).reference.upper
            if name+"/maximum" not in active and (best == upper or status and status["complete"]):
                if status and status["complete"] and best > status["best_size"]:
                    raise ValueError("new warm clique contradicts an existing maximum proof")
                maximum.update(state="complete", reason="global_upper_bound" if best == upper else "exhausted")
            existing = []
            for status_file in directory.glob("*/status.json"):
                status = read_json(status_file)
                if status.get("mode") == "target" and status["target"] == best:
                    existing.append((status_file.parent, status))
            shards = existing[0][1]["shards"] if existing else group["case"].get("shards", config.get("kissing_shards", 4))
            for shard in range(shards):
                prior = next((p for p, s in existing if s["shard"] == shard), None)
                output = prior or directory / f"target_best_{best}_{shard}"
                target_name = name+"/"+output.name
                add(target_name, "target", output, group=name, target=best, shard=shard, shards=shards)
                status_file = output / "status.json"
                if target_name not in active and status_file.exists():
                    status = read_json(status_file)
                    if status["complete"]:
                        state["jobs"][target_name].update(state="complete", reason="exhausted")
                    elif status["stop_reason"] == "output_limit":
                        state["jobs"][target_name].update(state="capped", reason="output_limit")
            for job_name, entry in state["jobs"].items():
                spec = entry["spec"]
                if spec["kind"] == "target" and spec.get("group") == name and spec["target"] < best:
                    entry.update(state="superseded", reason="larger_verified_witness_available")
                    if job_name in active and active[job_name][0].poll() is None:
                        active[job_name][0].terminate()

    def command_for(spec):
        out, kind = Path(spec["out"]), spec["kind"]
        if kind == "merge":
            return merge_command()
        if kind == "lines":
            return [sys.executable, str(ROOT / "seed_search.py"), "lines", "--out", str(out),
                    "--dimension", str(spec["dimension"]), "--alpha", spec["alpha"],
                    "--seeds", str(args.out / "seeds.json"), "--archive", str(args.out / "joined/fixed_angle_best.jsonl.gz"),
                    "--samples", str(config.get("samples_per_extension", 8192)),
                    "--capacity", str(config.get("reservoir_capacity", 512)),
                    "--seed", str(20261009+spec["dimension"]*1009+zlib.crc32(spec["alpha"].encode())),
                    "--seconds", str(args.slice_seconds)]
        if kind == "equiangular":
            return [sys.executable, str(ROOT / "disk_census.py"), "--dimension", str(spec["dimension"]),
                    "--alpha", spec["alpha"], "--out", str(out), "--resume", "--seconds", str(args.slice_seconds),
                    "--database-gib", str(args.database_gib), "--free-gib", str(args.free_gib)]
        group = pools[spec["group"]]
        directory = group["directory"]
        if kind == "blocks":
            return [sys.executable, str(ROOT / "seed_search.py"), "blocks", "--pool", str(directory),
                    "--out", str(out), "--seconds", str(args.slice_seconds),
                    "--seed", str(20261009+group["case"]["dimension"])]
        if kind == "classification":
            cap = state["pools"][spec["group"]]["initial_class_bytes"]+args.class_growth_gib*2**30
            return [sys.executable, str(ROOT / "pools.py"), "--out", str(directory), "--records", "1000000",
                    "--seconds", str(args.slice_seconds), "--minimum-target", str(group["best"]),
                    "--database-bytes", str(int(cap))]
        command = [str(ROOT / "native/build/clique_solver"), "--graph", str(directory / "graph.bin"),
                   "--out", str(out), "--mode", kind, "--target", str(spec["target"]),
                   "--warm", str(directory / "warm.txt"), "--seconds", str(args.slice_seconds),
                   "--output-bytes", str(int(args.output_mib*2**20))]
        if kind == "target":
            command += ["--shard", str(spec["shard"]), "--shards", str(spec["shards"])]
        if (out / "checkpoint.bin").exists():
            command.append("--resume")
        return command

    def launch(name, entry):
        spec = entry["spec"]
        out = Path(spec["out"])
        out.mkdir(parents=True, exist_ok=True)
        lock_path = (pools[spec["group"]]["directory"] / "collect.lock"
                     if spec["kind"] == "classification" else out / "owner.lock")
        try:
            previous = acquire(lock_path)
        except BlockingIOError:
            entry.update(reason="waiting_for_previous_owner", next_due=time.time()+10)
            return
        previous.close()
        if spec["kind"] == "classification":
            db = pools[spec["group"]]["directory"] / "classes.sqlite"
            cap = state["pools"][spec["group"]]["initial_class_bytes"]+args.class_growth_gib*2**30
            if db.exists() and class_database_bytes(db.parent) >= cap:
                entry.update(state="capped", reason="classification_growth_limit")
                return
        command = command_for(spec)
        log = (out / "process.log").open("a")
        environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True,
                                   preexec_fn=partial(parent_death_signal, os.getpid()))
        entry.update(state="running", pid=process.pid, command=command, last_started=time.time(), reason="running")
        active[name] = (process, log, time.monotonic())

    def finish(name, interrupted=False):
        process, log, _ = active.pop(name)
        code = process.wait()
        log.close()
        entry = state["jobs"][name]
        entry.update(returncode=code, pulses=entry["pulses"]+1, last_finished=time.time())
        if entry["state"] == "superseded":
            return
        if entry.pop("pause_requested", False):
            entry.update(state="paused", reason="operator_paused", next_due=0)
            return
        if entry.pop("resource_paused", False):
            entry.update(state="pending", reason="waiting_for_resources", next_due=time.time()+60)
            return
        spec = entry["spec"]
        if interrupted:
            entry.update(state="pending", reason="owner_stopped", next_due=0)
        elif code:
            failures = entry.get("failures", 0)+1
            entry.update(state="failed" if failures >= 3 else "pending", failures=failures,
                         reason="nonzero_exit", next_due=time.time()+min(1800, 60*failures))
        elif spec["kind"] in ("maximum", "target", "equiangular"):
            status = read_json(Path(spec["out"]) / "status.json")
            capped = status["stop_reason"] in ("output_limit", "database_limit", "order_limit")
            entry.update(state="complete" if status["complete"] else "capped" if capped else "pending",
                         reason=status["stop_reason"], progress=status, next_due=time.time())
        else:
            delay = args.merge_seconds if spec["kind"] == "merge" else 60 if spec["kind"] == "classification" else 0
            entry.update(state="pending", reason="slice_complete", next_due=time.time()+delay)

    checkpoint()
    try:
        for index, source in enumerate(args.source):
            old = read_json(source / "run.json")["config"]
            for group in old.get("equiangular", []):
                alpha_name = group["alpha"].replace("/", "_").replace("(", "").replace(")", "")
                for d in group["dimensions"]:
                    directory = source / f"eq_d{d:03d}_a{alpha_name}"
                    status = read_json(directory / "status.json")
                    if not status["complete"]:
                        add(f"legacy{index}/{directory.name}", "equiangular", directory, dimension=d, alpha=group["alpha"])
            for case in old.get("kissing", []):
                name = f"kn_d{case['dimension']:03d}_{case['pool']}_c{case['copies']}"
                register_pool(f"legacy{index}/{name}", source / name, case)
        for case in config.get("kissing_new", []):
            name = f"kn_d{case['dimension']:03d}_{case['pool']}_c{case['copies']}"
            register_pool("new/"+name, args.out / name, case)
        prepare_seeds(args.out / "seeds.json", [*args.source, *args.primary, *args.seed_source],
                      include_golden=config.get("golden_seeds", True))
        for group in config.get("equiangular_search", []):
            for d in group["dimensions"]:
                name = f"eq_search_d{d:03d}_a{group['alpha'].replace('/', '_')}"
                add(name, "lines", args.out / name, dimension=d, alpha=group["alpha"])
        add("merge", "merge", args.out / "joined")
        discover()
        apply_control(args.out, state, active)
        state["reason"] = "running"
        checkpoint()
        last_discover, last_checkpoint = time.monotonic(), time.monotonic()
        while not stopping and (state["deadline"] is None or time.time() < state["deadline"]):
            apply_control(args.out, state, active)
            resources = resource_snapshot(args.out)
            constrained = resources["free_gib"] < args.free_gib or resources["available_memory_gib"] < args.memory_free_gib
            for name, (process, _, launched) in list(active.items()):
                if process.poll() is not None:
                    finish(name)
                elif time.monotonic()-launched > args.slice_seconds+600:
                    os.killpg(process.pid, signal.SIGKILL)
                    finish(name)
                    state["jobs"][name]["reason"] = "pulse_watchdog"
                elif constrained and state["jobs"][name]["spec"]["kind"] not in SMALL_WRITERS:
                    state["jobs"][name]["resource_paused"] = True
                    process.terminate()
            if time.monotonic()-last_discover >= 30:
                discover()
                last_discover = time.monotonic()
            pending = sorted(((name, entry) for name, entry in state["jobs"].items()
                              if entry["state"] == "pending" and entry.get("next_due", 0) <= time.time()),
                             key=lambda pair: (pair[1].get("last_started", 0),
                                               0 if pair[1]["spec"]["kind"] == "merge" else 1, pair[0]))
            for name, entry in pending:
                if len(active) >= args.slots or stopping:
                    break
                if resources["free_gib"] < 5 or resources["available_memory_gib"] < 4:
                    break
                if constrained and entry["spec"]["kind"] not in SMALL_WRITERS:
                    entry["reason"] = "waiting_for_resources"
                    continue
                launch(name, entry)
                checkpoint()
            state["reason"] = "resource_limited_search" if constrained else "running"
            if time.monotonic()-last_checkpoint >= 5:
                checkpoint()
                last_checkpoint = time.monotonic()
            time.sleep(.25)
        state["reason"] = "signal" if stopping else "wall_time_limit"
    except BaseException as error:
        state.update(reason="owner_error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        for process, *_ in active.values():
            if process.poll() is None:
                process.terminate()
        grace = time.monotonic()+90
        for name in list(active):
            process = active[name][0]
            try:
                process.wait(timeout=max(.1, grace-time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            finish(name, interrupted=True)
        checkpoint()
        if (args.out / "seeds.json").exists():
            try:
                for group in pools.values():
                    recover_classifier(group["directory"])
                    refresh_warm(group["directory"])
                with (args.out / "final_merge.log").open("a") as log:
                    result = subprocess.run(merge_command(), stdout=log, stderr=subprocess.STDOUT, timeout=600,
                                            preexec_fn=partial(parent_death_signal, os.getpid()))
                state["final_merge_returncode"] = result.returncode
            except Exception as error:
                state["final_merge_error"] = f"{type(error).__name__}: {error}"
        state["sessions"][-1]["finished"] = time.time()
        checkpoint()
        for lock in reversed(locks):
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "continuous_grid.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--primary", type=Path, action="append", default=[])
    parser.add_argument("--seed-source", type=Path, action="append", default=[])
    parser.add_argument("--slots", type=int, default=24)
    parser.add_argument("--slice-seconds", type=float, default=300)
    parser.add_argument("--merge-seconds", type=float, default=1800)
    parser.add_argument("--hours", type=float, default=0, help="0: no overall time limit")
    parser.add_argument("--free-gib", type=float, default=128)
    parser.add_argument("--memory-free-gib", type=float, default=16)
    parser.add_argument("--database-gib", type=float, default=24)
    parser.add_argument("--class-growth-gib", type=float, default=4)
    parser.add_argument("--output-mib", type=float, default=256)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--status", action="store_true", help="read-only controller and best-size snapshot")
    args = parser.parse_args()
    if args.slots < 1 or not all(math.isfinite(x) and x > 0 for x in
                               (args.slice_seconds, args.merge_seconds, args.database_gib, args.class_growth_gib, args.output_mib)):
        parser.error("invalid positive limits")
    if not all(math.isfinite(x) and x >= 0 for x in (args.hours, args.free_gib, args.memory_free_gib)):
        parser.error("invalid resource reserve or hours")
    args.out = args.out.resolve()
    args.config = args.config.resolve()
    for name in ("source", "primary", "seed_source"):
        setattr(args, name, [p.resolve() for p in getattr(args, name)])
    if args.status:
        state = read_json(args.out / "run.json")
        lines = []
        for entry in state["jobs"].values():
            spec = entry["spec"]
            path = Path(spec["out"]) / "summary.json"
            if spec["kind"] == "lines" and path.exists():
                summary = read_json(path)
                lines.append({"dimension": spec["dimension"], "alpha": spec["alpha"],
                              "size": summary["best_size"], "classes": summary["geometric_class_count"],
                              "iterations": summary["iterations"]})
        print(json.dumps({"pid": state["pid"], "reason": state["reason"], "updated": state["updated"],
                          "deadline": state["deadline"], "resources": state["resources"],
                          "states": dict(Counter(j["state"] for j in state["jobs"].values())),
                          "active": state["active"], "pools": state["pools"], "line_searches": lines}, indent=2))
        return
    if args.detach:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "owner.log").open("a") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                        *(x for x in sys.argv[1:] if x != "--detach")],
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"owner_pid": process.pid, "out": str(args.out)}), flush=True)
        return
    run(args)


if __name__ == "__main__":
    main()
