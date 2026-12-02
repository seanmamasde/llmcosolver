"""Persistent root coverage, with optional handoff after the first target hit."""

import argparse
import ctypes
import fcntl
import gzip
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path

from .chain import augment, best_union, configure_shard_caches, wait_for
from .refine import require_owner
from .results import atomic_json, checked, export, load_bank, merge_best, merge_stage, summary, unmet
from .root_queue import RootQueue, fork_remaining
from ..domain.sizes import get_optimal_size


def parent_death_signal(parent):
    library = ctypes.CDLL(None, use_errno=True)
    if library.prctl(1, signal.SIGTERM, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot bind child lifetime to its owner")
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGTERM)


def stops_on_hit(cfg, n):
    return (not cfg.get("stage_seconds") and n == cfg["targets"][0]
             and cfg.get("stop_after_first_hit", len(cfg["targets"]) > 1))


def coverage_tree(cfg):
    from ..preset import tree_config
    values = cfg.get("tree_budget", {})
    allowed = {"expansions", "max_nodes_per_tree", "max_depth_H", "lookahead_depth",
               "k_children", "overgenerate_factor", "max_expansions_per_node"}
    if values.keys() - allowed or any(type(v) is not int or v < 1 for v in values.values()):
        raise ValueError("expected positive integer evaluation tree budgets")
    return replace(tree_config(), **values)


def jump_pools(cfg):
    """Optional external record targets and starting sets for non-consecutive stages."""
    return json.loads(Path(cfg["seed_file"]).read_text())["pools"] if cfg.get("seed_file") else None


def timed_durations(cfg):
    durations = cfg.get("stage_seconds")
    if durations is None:
        return None
    targets = cfg["targets"]
    step = (lambda a, b: b > a) if cfg.get("seed_file") else (lambda a, b: b == a+1)
    if (not targets or len(durations) != len(targets) or targets[0] < 2
            or not all(step(a, b) for a, b in zip(targets, targets[1:]))):
        raise ValueError("timed coverage needs consecutive targets and one duration per target")
    for i, value in enumerate(durations):
        if value is None:
            if i != len(durations)-1:
                raise ValueError("only the final stage may use the remaining allocation")
        elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("timed stage durations must be finite and positive")
    return durations


def open_phase_window(cfg, n, *, now=None):
    """Publish a persistent window after readiness; the final stage uses the tail."""
    durations = timed_durations(cfg)
    position = cfg["targets"].index(n)
    path = Path(cfg["out"]) / "windows" / f"n_{n}.json"
    if path.exists():
        return json.loads(path.read_text())
    start = (time.time() if now is None else now)+2
    cutoff = cfg["deadline"]-cfg.get("shutdown_margin", 600)
    fixed_remaining = sum(value or 0 for value in durations[position:])
    if start+fixed_remaining >= cutoff:
        raise RuntimeError("not enough allocation remains for the requested full timed stages")
    end = cutoff if durations[position] is None else start+durations[position]
    window = dict(n=n, source_n=n-1, start_epoch=start, end_epoch=end,
                  seconds=end-start, requested_seconds=durations[position],
                  policy="remaining_allocation" if durations[position] is None else "fixed_duration")
    atomic_json(path, window)
    return window


def advance_timed_phase(cfg, state, session, bank, queue, ingest, *, now=None):
    """Commit all prior-shard results before deriving the next predecessor pool."""
    supplied_now = now is not None
    now = time.time() if now is None else now
    n, shards = state["current_n"], cfg.get("shards", 8)
    if n in state["phase_completed"] or (Path(cfg["out"]) / "STOP_COVERAGE").exists():
        return False
    windows = state.setdefault("windows", {})
    if str(n) not in windows:
        if all((session / "ready" / f"shard{i}.json").exists() for i in range(shards)):
            windows[str(n)] = open_phase_window(cfg, n, now=now)
            return True
        return False
    window = windows[str(n)]
    done = all((session / f"shard{i}" / f"n_{n}" / "done.json").exists() for i in range(shards))
    if now < window["end_epoch"] or not done:
        return False
    ingest()
    state["phase_completed"].append(n)
    position = cfg["targets"].index(n)
    if position+1 < len(cfg["targets"]):
        next_n = cfg["targets"][position+1]
        prepare_phase(cfg, next_n, bank, queue)
        state["current_n"] = next_n
        # Seed preparation is outside the next target's requested search budget.
        windows[str(next_n)] = open_phase_window(cfg, next_n, now=now if supplied_now else None)
    return True


def prepare_phase(cfg, n, bank, queue):
    out = Path(cfg["out"])
    path = out / "pools" / f"n_{n}.json"
    jumps = jump_pools(cfg)
    if path.exists():
        data = json.loads(path.read_text())
    elif jumps:
        pool = jumps[str(n)]
        roots = augment(n, pool["sets"])
        data = dict(n=n, source_n=pool["source_n"], source_sets=len(pool["sets"]), sets=roots,
                    target_size=pool["target_size"], best_seed_size=max(map(len, roots)),
                    root_size_counts=dict(sorted(Counter(map(len, roots)).items())),
                    seed_policy="external_records_v1", record=pool["record"])
    else:
        roots = augment(n, bank[n-1])
        data = dict(n=n, source_n=n-1, source_sets=len(bank[n-1]), sets=roots,
                     target_size=get_optimal_size(n), best_seed_size=max(map(len, roots)))
    if data.get("seed_policy") not in (None, "external_records_v1"):
        raise ValueError("unsupported seed policy")
    count = queue.prepare(n, data["sets"], data["target_size"], cfg["seed"], stops_on_hit(cfg, n))
    if len(bank[n][0]) == data["target_size"]:
        queue.record_hit(n, bank[n][0], {"kind": "existing_archive"})
    elif data["best_seed_size"] == data["target_size"]:
        queue.record_hit(n, next(s for s in data["sets"] if len(s) == data["target_size"]),
                         {"kind": "seed_augmentation"})
    atomic_json(path.with_suffix(".meta.json"), {k: v for k, v in data.items() if k != "sets"})
    atomic_json(path, data)  # Readiness marker is published after the queue commit.
    return count


def prepare(cfg):
    timed_durations(cfg)
    out = Path(cfg["out"])
    source = Path(cfg["source_run"]) / "eval_results"
    if (out / "eval_results").exists():
        raise ValueError("output archive already exists; resume rather than prepare again")
    bank = load_bank(source / "best_sets.json")
    jumps = jump_pools(cfg)
    for n in cfg["targets"] if jumps else ():
        # A new n starts from its external seeds only, never from the record witness.
        bank.setdefault(n, merge_best(n, (), jumps[str(n)]["sets"]))
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source / "summary.json").read_text())
    shutil.copytree(source, out / "eval_results",
                    ignore=shutil.ignore_patterns("best_sets.*", "summary.json", "*.tmp", "*.lock"))
    export(bank, out / "eval_results", {k: metadata[k] for k in (
        "sources", "generation", "stage_updates", "coverage_updates") if k in metadata})
    baseline = dict(instances=summary(bank), unmet=unmet(bank), source=Path(cfg["source_run"]).name)
    atomic_json(out / "baseline_summary.json", baseline)
    atomic_json(out / "eval_results/run_baselines" / f"{cfg['run_id']}.json", baseline)
    if cfg.get("continue_from_queue"):
        if len(cfg["targets"]) != 1 or stops_on_hit(cfg, cfg["targets"][0]):
            raise ValueError("remaining-root continuation requires one target with no stop on hit")
        n = cfg["targets"][0]
        continuation = fork_remaining(Path(cfg["source_run"]) / "queue.sqlite", out / "queue.sqlite", n)
        atomic_json(out / "continuation.json", continuation)
        atomic_json(out / "eval_results/run_baselines" / f"{cfg['run_id']}_continuation.json",
                    {**continuation, "source": Path(cfg["source_run"]).name+"/queue.sqlite"})
        atomic_json(out / "pools" / f"n_{n}.json",
                    json.loads((Path(cfg["source_run"]) / "pools" / f"n_{n}.json").read_text()))
    queue = RootQueue(out / "queue.sqlite")
    try:
        count = prepare_phase(cfg, cfg["targets"][0], bank, queue)
    finally:
        queue.close()
    print(json.dumps(dict(first_target=cfg["targets"][0], unique_roots=count)), flush=True)


def stored_result(row, compact=False):
    """Keep all witnesses/metrics/seeds while optionally omitting historical nodes."""
    if not compact:
        return row
    return {**{key: value for key, value in row.items() if key != "full_tree"},
            "tree_summary": {key: value for key, value in row["full_tree"].items()
                             if key not in ("nodes", "creation_to_dump_id")},
            "artifact_policy": "compact_results_latest_live_v1"}


def worker(cfg, shard, shards, session):
    from ..train.bootstrap import _bootstrap_rank_local_cuda_for_vllm

    out = Path(cfg["out"])
    deadline = cfg["deadline"] - cfg.get("shutdown_margin", 600)
    durations = timed_durations(cfg)
    compact = cfg.get("compact_artifacts", False)
    configure_shard_caches(cfg.get("cache_root", out / "cache"), shard)
    os.environ["TG_USE_VLLM"] = "1"
    _bootstrap_rank_local_cuda_for_vllm()
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE", "ROLE_NAME",
                "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
                "TORCHELASTIC_USE_AGENT_STORE", "TORCHELASTIC_ERROR_FILE"):
        os.environ.pop(key, None)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", OMP_NUM_THREADS="2")
    os.environ["VLLM_PORT"] = str(51000+100*shard)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from ..domain.chat import render_chat
    from ..domain.prompt import build_messages, full_remove_menu
    from ..domain.solver import Solver
    from .batch import run_batch

    first = json.loads((out / "pools" / f"n_{cfg['targets'][0]}.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    engine = LLM(model=cfg["model"], dtype="bfloat16", tensor_parallel_size=1, enable_lora=True,
                 max_lora_rank=32, max_loras=1, max_model_len=4096, max_num_seqs=512,
                 gpu_memory_utilization=cfg.get("gpu_memory_utilization", .55), kv_cache_memory_bytes=cfg.get("kv_cache_gib", 8)*1024**3,
                 enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0})
    lora = LoRARequest(f"fixed_checkpoint{cfg['checkpoint']}", cfg["checkpoint"], cfg["adapter"])
    config = coverage_tree(cfg)
    with full_remove_menu():
        prompt = render_chat(tokenizer, build_messages(Solver(first["n"], first["sets"][0]),
                                                      turns_remaining=config.max_depth_H), add_generation_prompt=True)
    engine.generate([prompt]*4, SamplingParams(n=config.k_children*config.overgenerate_factor, max_tokens=24, temperature=1, top_p=1,
                                              top_k=-1, seed=shard), lora_request=lora, use_tqdm=False)
    atomic_json(session / "ready" / f"shard{shard}.json", {"time": time.time()})
    wait_for([session / "ready" / f"shard{i}.json" for i in range(shards)], session, min(deadline, time.time()+1800))
    queue = RootQueue(out / "queue.sqlite")
    try:
        for position, n in enumerate(cfg["targets"]):
            if durations and n in json.loads((out / "state.json").read_text()).get("phase_completed", []):
                continue
            if time.time() >= deadline or (out / "STOP_COVERAGE").exists():
                break
            pool_path = out / "pools" / f"n_{n}.json"
            while not pool_path.exists() and time.time() < deadline:
                if (out / "STOP_COVERAGE").exists() or list(session.glob("failure_*.json")):
                    return
                time.sleep(.5)
            if not pool_path.exists():
                break
            window = None
            if durations:
                window_path = out / "windows" / f"n_{n}.json"
                while not window_path.exists() and time.time() < deadline:
                    if (out / "STOP_COVERAGE").exists() or list(session.glob("failure_*.json")):
                        return
                    time.sleep(.5)
                if not window_path.exists():
                    break
                window = json.loads(window_path.read_text())
            phase_deadline = window["end_epoch"] if window else deadline
            data = json.loads(pool_path.read_text())
            target = data["target_size"]
            directory = session / f"shard{shard}" / f"n_{n}"
            directory.mkdir(parents=True, exist_ok=True)
            progress = dict(n=n, shard=shard, batches=0, trees_run=0, completed_trees=0,
                            interrupted_trees=0, generated_tokens=0, best_sets=best_union(data["sets"]),
                              active_roots=[], started_at=time.time(), updated_at=time.time())
            if compact:
                progress["live_checkpoint"] = "../live_checkpoints/current/live.jsonl.gz"
            if window:
                progress.update(window_start_epoch=window["start_epoch"], window_end_epoch=window["end_epoch"])
            recorded_hit = queue.hit(n) is not None

            def stopped():
                if (out / "STOP_COVERAGE").exists() or list(session.glob("failure_*.json")):
                    return True
                return stops_on_hit(cfg, n) and queue.hit(n) is not None

            while window and time.time() < window["start_epoch"] and not stopped():
                time.sleep(max(0, min(.5, window["start_epoch"]-time.time())))
            while time.time() < phase_deadline and not stopped():
                if shutil.disk_usage(out).free < cfg.get("free_gib", 20)*2**30:
                    raise RuntimeError("low free space; preserving completed root work")
                claims = queue.claim(n, shard, 4)
                if not claims:
                    time.sleep(.5)
                    continue
                progress.update(pass_id=claims[0]["pass_id"], active_roots=[t["root_id"] for t in claims],
                                updated_at=time.time())
                atomic_json(directory / "progress.json", progress)
                tasks = [(dict(cohort=f"coverage_{n}_pass{t['pass_id']}", index=t["root_id"], n=n,
                               state=t["state"], optimal=target, steps_remaining=config.max_depth_H), t["seed"])
                         for t in claims]

                def on_target(index, values):
                    nonlocal recorded_hit
                    if not recorded_hit:
                        queue.record_hit(n, values, dict(kind="search", shard=shard,
                                                        pass_id=claims[index]["pass_id"], root_id=claims[index]["root_id"]))
                        recorded_hit = True

                batch_id = progress["batches"]
                trace_path = directory / "traces" / f"batch_{batch_id:06d}.jsonl.gz"
                if not compact:
                    trace_path.parent.mkdir(exist_ok=True)
                temporary = trace_path.with_suffix(".tmp")
                snapshots = ((directory / progress["live_checkpoint"]).parent if compact else
                             directory / "live_checkpoints" / f"batch_{batch_id:06d}")
                with (nullcontext(None) if compact else gzip.open(temporary, "wt")) as trace:
                    result = run_batch(engine, tokenizer, lora, tasks, config, deadline_epoch=phase_deadline,
                                       capture=True, trace=trace,
                                       snapshot_dir=snapshots,
                                        snapshot_interval=cfg.get("snapshot_interval",120), max_model_len=4096,
                                        startup_snapshot=batch_id == 0 and cfg.get('launch') == 'extern',
                                       require_all_remove_candidates=True, on_target=on_target,
                                       stop_requested=stopped)
                if not compact:
                    temporary.replace(trace_path)
                result_path = directory / f"batch_{batch_id:06d}.jsonl.gz"
                temporary = result_path.with_suffix(".tmp")
                with gzip.open(temporary, "wt") as handle:
                    for claim, row in zip(claims, result["roots"], strict=True):
                        for values in row["best_sets"]:
                            checked(n, values)
                        handle.write(json.dumps(dict(task=claim, result=stored_result(row, compact)))+"\n")
                temporary.replace(result_path)
                for claim, row in zip(claims, result["roots"], strict=True):
                    queue.finish(claim, row["interrupted"], row["full_tree"]["stop_reason"])
                    progress["interrupted_trees" if row["interrupted"] else "completed_trees"] += 1
                progress["best_sets"] = best_union(progress["best_sets"], *[r["best_sets"] for r in result["roots"]])
                progress.update(batches=batch_id+1, trees_run=progress["trees_run"]+len(claims), active_roots=[],
                                generated_tokens=progress["generated_tokens"]+result["generated_tokens"],
                                best_size=len(progress["best_sets"][0]), updated_at=time.time())
                atomic_json(directory / "progress.json", progress)
                print(f"COVERAGE_BATCH n={n} shard={shard} pass={claims[0]['pass_id']} "
                      f"trees={progress['trees_run']} best={progress['best_size']}", flush=True)
            progress.update(stop_reason="optimal_found" if stops_on_hit(cfg, n) and queue.hit(n) else "deadline_or_stop",
                            best_size=len(progress["best_sets"][0]), updated_at=time.time())
            atomic_json(directory / "progress.json", progress)
            atomic_json(directory / "done.json", progress)
            if not durations and position == 0 and not queue.hit(n):
                break
    finally:
        queue.close()


def serve(config_path, bootstrap=False):
    cfg = json.loads(Path(config_path).read_text())
    out = Path(cfg["out"])
    shards = cfg.get("shards", 8)
    durations = timed_durations(cfg)
    if type(shards) is not int or shards < 1:
        raise ValueError("a positive worker/GPU count is required")
    require_owner(cfg)
    if bootstrap:
        with (out / "owner.log").open("a") as log:
            p = subprocess.Popen([sys.executable, "-m", "llmcosolver.ssset.eval.coverage", "--config", str(config_path)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, cwd=cfg["project_root"])
        print(json.dumps(dict(pid=p.pid, host=cfg["compute_host"], jobid=cfg["jobid"])), flush=True)
        return
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        (out / "STOP_COVERAGE").touch()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    lock = (out / "owner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    identity = {k: cfg[k] for k in ("model", "adapter", "checkpoint", "targets", "seed", "source_run")}
    identity["stop_after_first_hit"] = stops_on_hit(cfg, cfg["targets"][0])
    if "tree_budget" in cfg:
        coverage_tree(cfg)
        identity["tree_budget"] = cfg["tree_budget"]
    if durations:
        identity["stage_seconds"] = durations
    if cfg.get("seed_file"):
        identity.update(seed_file=cfg["seed_file"],
                        seed_file_sha256=hashlib.sha256(Path(cfg["seed_file"]).read_bytes()).hexdigest())
    if cfg.get("compact_artifacts", False):
        identity["artifact_policy"] = "compact_results_latest_live_v1"
    previous_identity = dict(state.get("identity", identity))
    previous_identity.setdefault("stop_after_first_hit", len(previous_identity["targets"]) > 1)
    if previous_identity != identity:
        raise ValueError("coverage resume identity differs")
    old_pid = state.get("srun_pid")
    if old_pid and state.get("host") == cfg["compute_host"]:
        try:
            command = Path(f"/proc/{old_pid}/cmdline").read_bytes()
        except FileNotFoundError:
            command = b""
        if str(Path(config_path).resolve()).encode() in command and b"srun" in command:
            raise RuntimeError("the previous owned GPU step is still alive")
    attempt = state.get("attempt", 0)+1
    session = out / "sessions" / f"attempt{attempt}"
    session.mkdir(parents=True, exist_ok=False)
    archive = out / "eval_results"
    metadata = json.loads((archive / "summary.json").read_text())
    bank = load_bank(archive / "best_sets.json")
    state.update(format="ssset-timed-coverage-v1" if durations else "ssset-root-coverage-v1",
                 identity=identity, pid=os.getpid(), status="starting",
                 jobid=cfg["jobid"], host=cfg["compute_host"], deadline=cfg["deadline"],
                  search_deadline=cfg["deadline"]-cfg.get("shutdown_margin", 600), targets=cfg["targets"],
                  shards=shards, stop_after_first_hit=stops_on_hit(cfg, cfg["targets"][0]),
                 attempt=attempt, session=str(session.relative_to(out)), current_n=cfg["targets"][0],
                 generation=metadata["generation"], published_generation=state.get("published_generation", -1),
                  phase_completed=state.get("phase_completed", []))
    state["artifact_policy"] = identity.get("artifact_policy", "full_traces_v1")
    queue = RootQueue(out / "queue.sqlite")
    if durations:
        state["stage_seconds"] = durations
        state.setdefault("windows", {})
        remaining = [n for n in cfg["targets"] if n not in state["phase_completed"]]
        state["current_n"] = remaining[0] if remaining else cfg["targets"][-1]
    elif (len(cfg["targets"]) > 1 and stops_on_hit(cfg, cfg["targets"][0])
            and queue.hit(cfg["targets"][0]) and (out/"pools"/f"n_{cfg['targets'][1]}.json").exists()):
        state["current_n"] = cfg["targets"][1]
        state["phase_completed"] = [cfg["targets"][0]]
    else:
        state["phase_completed"] = []
    for key in ("error", "returncode", "srun_pid", "launcher_pid"):
        state.pop(key, None)
    (out / "STOP_COVERAGE").unlink(missing_ok=True)
    publisher = publish_log = child = None
    publishing_generation = None
    next_publish = 0
    signatures = {}

    def save():
        seed_pools = state.setdefault("seed_pools", {})
        for n in cfg["targets"]:
            path = out / "pools" / f"n_{n}.meta.json"
            if str(n) not in seed_pools and path.exists():
                seed_pools[str(n)] = json.loads(path.read_text())
        state.update(updated_at=time.time(), unmet=unmet(bank),
                     coverage={str(n): queue.stats(n) for n in cfg["targets"]})
        if time.time()-state.get("disk", {}).get("checked_at", 0) >= 30:
            state["disk"] = dict(shared_free_gib=shutil.disk_usage(out).free/2**30,
                                 reserve_gib=cfg.get("free_gib", 20), checked_at=time.time())
        atomic_json(state_path, state)

    def poll_publish():
        nonlocal publisher, publish_log, next_publish, publishing_generation
        if not cfg.get("hf_repo"):
            return
        if publisher is not None and publisher.poll() is not None:
            state["last_publish_returncode"] = publisher.wait()
            if not publisher.returncode:
                state["published_generation"] = publishing_generation
            publish_log.close()
            publisher = None
            next_publish = time.time()+120
        if publisher is None and state["published_generation"] < state["generation"] and time.time() >= next_publish:
            publish_log = (out / "publish.log").open("a")
            env = dict(os.environ, HF_HOME=cfg["hf_home"])
            publishing_generation = state["generation"]
            publisher = subprocess.Popen([cfg["host_python"], "-m", "llmcosolver.ssset.eval.results", "publish",
                                           "--out", str(archive), "--repo", cfg["hf_repo"], "--message",
                                           f"Update SSSet {cfg['run_id']} generation {publishing_generation}",
                                           "--path-in-repo", cfg.get("hf_path_in_repo", "eval_results")],
                                         stdout=publish_log, stderr=subprocess.STDOUT, env=env,
                                         preexec_fn=partial(parent_death_signal, os.getpid()))

    def ingest():
        changes = []
        for n in cfg["targets"]:
            pools = []
            hit = queue.hit(n)
            if hit:
                pools.append([hit["solution"]])
            for path in sorted((out / "sessions").glob(f"attempt*/shard*/n_{n}/progress.json")):
                stamp = path.stat().st_mtime_ns
                if signatures.get(path) != stamp:
                    pools.append(json.loads(path.read_text())["best_sets"])
                    signatures[path] = stamp
            if pools:
                before = bank[n]
                current = best_union(before, *pools)
                updates = merge_stage(bank, n, current)
                changes.extend(u for u in updates if u["kind"] == "verified_embedding"
                               or u["previous_size"] != u["best_size"]
                               or u["previous_count"] != u["solution_count"])
        if changes:
            state["generation"] += 1
            metadata["generation"] = state["generation"]
            metadata.setdefault("coverage_updates", []).append(dict(run=cfg["run_id"], time=time.time(), changes=changes))
            export(bank, archive, {k: metadata[k] for k in ("sources", "generation", "stage_updates", "coverage_updates") if k in metadata})
        return changes

    try:
        free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        if len(free.split()) != shards or min(map(int, free.split())) < 80*1024:
            raise RuntimeError(f"{shards} allocated GPUs with at least80GiB free each are required")
        queue.recover_interrupted()
        save()
        command = [cfg["host_python"], "-m", "llmcosolver.ssset.eval.refine", "--launch-stage",
                   "--config", str(Path(config_path).resolve())]
        child_env = os.environ.copy()
        launch = cfg.get('launch', 'srun')
        if launch == 'extern':
            from .extern import allocate
            assignment = allocate(cfg)
            atomic_json(session / 'allocation.json', assignment)
            child_env['CUDA_VISIBLE_DEVICES'] = ','.join(assignment['gpu_uuids'])
        elif launch == 'srun':
            command = ["srun", "--overlap", f"--jobid={cfg['jobid']}", "-N1", "-n1",
                       f"-c{cfg.get('cpus', shards*4)}", "--cpu-bind=none", "--kill-on-bad-exit=1", *command]
        else:
            raise ValueError(f'unknown coverage launch mode {launch!r}')
        with (session / "launcher.log").open("a") as log:
            child = subprocess.Popen(command, env=child_env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     preexec_fn=partial(parent_death_signal, os.getpid()))
            state.update(status="running", launch=launch, launcher_pid=child.pid, srun_pid=child.pid if launch == 'srun' else None)
            last_ingest = 0
            while child.poll() is None:
                now = time.time()
                poll_publish()
                if durations:
                    if publisher is None:
                        if advance_timed_phase(cfg, state, session, bank, queue, ingest):
                            last_ingest = now
                        elif now-last_ingest >= cfg.get("publish_interval", 900):
                            ingest()
                            last_ingest = now
                    save()
                    if stopping:
                        try:
                            child.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            child.terminate()
                        break
                    time.sleep(1)
                    continue
                first = cfg["targets"][0]
                done = all((session/f"shard{i}/n_{first}/done.json").exists() for i in range(shards))
                hit = queue.hit(first)
                transition = (len(cfg["targets"]) > 1 and stops_on_hit(cfg, first)
                              and done and hit and state["current_n"] == first)
                if transition or now-last_ingest >= cfg.get("publish_interval", 900):
                    if publisher is None:
                        ingest()
                        last_ingest = now
                        if transition:
                            if first not in state["phase_completed"]:
                                state["phase_completed"].append(first)
                            state["current_n"] = cfg["targets"][1]
                            prepare_phase(cfg, cfg["targets"][1], bank, queue)
                save()
                if stopping:
                    try:
                        child.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        child.terminate()
                    break
                time.sleep(5)
            code = child.wait()
        if publisher is not None:
            publisher.wait(timeout=180)
            poll_publish()
        ingest()
        if durations:
            advance_timed_phase(cfg, state, session, bank, queue, ingest)
        state.update(status="completed_allocation" if code == 0 else "worker_failed", returncode=code)
        if durations and code == 0 and all(n in state["phase_completed"] for n in cfg["targets"]):
            state["status"] = "completed_plan"
        if (out / "STOP_COVERAGE").exists():
            state["status"] = "stopped"
        if code == 0:
            state["session_finished_targets"] = [n for n in cfg["targets"] if all(
                (session/f"shard{i}/n_{n}/done.json").exists() for i in range(shards))]
        save()
        until = min(time.time()+300, cfg["deadline"]-60)
        while cfg.get("hf_repo") and state["published_generation"] < state["generation"] and time.time()<until:
            poll_publish()
            save()
            time.sleep(2)
    except BaseException as exc:
        state.update(status="owner_error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=120)
        if publisher is not None and publisher.poll() is None:
            publisher.terminate()
            publisher.wait(timeout=30)
        if publish_log is not None:
            publish_log.close()
        save()
        queue.close()
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.prepare:
        prepare(cfg)
    elif args.worker:
        rank, size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        if size != cfg.get("shards", 8):
            parser.error("distributed worker count differs from configured allocation")
        state = json.loads((Path(cfg["out"])/"state.json").read_text())
        session = Path(cfg["out"])/state["session"]
        try:
            worker(cfg, rank, size, session)
        except BaseException as exc:
            atomic_json(session/f"failure_{rank}.json", {"error": repr(exc), "time": time.time()})
            raise
    else:
        serve(args.config, args.bootstrap)


if __name__ == "__main__":
    main()
