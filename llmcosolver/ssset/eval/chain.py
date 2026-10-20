"""Sequential fixed-time targets with filesystem coordination across GPU shards."""

import gzip
import json
import os
import shutil
import time
from pathlib import Path

from llmcosolver.ssset.domain.prompt import (
    build_messages,
    full_remove_menu,
)
from llmcosolver.ssset.domain.chat import render_chat
from llmcosolver.ssset.domain.solver import Solver, greedy_fill
from llmcosolver.ssset.domain.sizes import get_optimal_size
from extremal.problems.salem_spencer.verifier import is_valid

from ..preset import tree_config
from .tree.chain_state import seed_order, seeds_for_trees


def atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False) + "\n")
    temporary.replace(path)


def best_union(*pools):
    values = {tuple(sorted(s)) for pool in pools for s in pool}
    size = max(map(len, values), default=0)
    return sorted(s for s in values if len(s) == size)


def augment(n, seeds):
    variants = set()
    for values in seeds:
        base = tuple(x - min(values) + 1 for x in sorted(values))
        for shift in range(n - max(base) + 1):
            moved = tuple(x + shift for x in base)
            for variant in (moved, tuple(sorted(n + 1 - x for x in moved))):
                variants.add(variant)
                variants.add(tuple(greedy_fill(n, variant)))
    return sorted(variants, key=lambda s: (-len(s), s))


def dynamic_window(start, end, seconds, fill_tail=False):
    finish = min(start + seconds, end)
    full = finish - start >= seconds
    return {
        "run": finish > start and (full or fill_tail),
        "start_epoch": start,
        "end_epoch": finish,
        "full_window_completed": full,
    }


def wait_for(paths, session, deadline):
    while not all(path.exists() for path in paths):
        failures = list(session.glob("failure_*.json"))
        if failures:
            raise RuntimeError(f"peer failed: {failures[0].read_text()}")
        if time.time() >= deadline:
            raise TimeoutError(f"timed out waiting for {paths}")
        time.sleep(0.5)


def configure_shard_caches(root, shard):
    """Independent single-GPU engines must not race over rank_0 compile caches."""
    root = Path(root).resolve() / f"shard{shard}"
    for key, name in (
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("VLLM_CACHE_ROOT", "vllm"),
    ):
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def worker(args, shard, shards, session):
    # torchrun coordinates launch only. vLLM must receive a single GPU and no
    # training process-group environment, just like an isolated rollout worker.
    configure_shard_caches(
        os.environ.get("SSSET_EVAL_CACHE_DIR", args.output / "jit"), shard
    )
    from ..train.bootstrap import _bootstrap_rank_local_cuda_for_vllm

    os.environ["TG_USE_VLLM"] = "1"
    _bootstrap_rank_local_cuda_for_vllm()
    for key in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "ROLE_NAME",
        "TORCHELASTIC_RUN_ID",
        "TORCHELASTIC_RESTART_COUNT",
        "TORCHELASTIC_MAX_RESTARTS",
        "TORCHELASTIC_USE_AGENT_STORE",
        "TORCHELASTIC_ERROR_FILE",
    ):
        os.environ.pop(key, None)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", OMP_NUM_THREADS="2")
    os.environ["VLLM_PORT"] = str(
        int(os.environ.get("SSSET_VLLM_PORT_BASE", "50000")) + 100 * shard
    )
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from .batch import run_batch

    out = args.output
    deadline = args.deadline - 300 if args.deadline is not None else float("inf")
    initial = json.loads(args.seeds.read_text())["sets"]
    if not initial or not all(s and is_valid(s, args.targets[0] - 1) for s in initial):
        raise ValueError("initial seeds must be nonempty feasible predecessor sets")
    config = tree_config()
    base_seed = getattr(args, "seed", 1729)
    horizon = config.max_depth_H
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    engine = LLM(
        model=str(args.model),
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        max_model_len=4096,
        max_num_seqs=512,
        gpu_memory_utilization=0.55,
        kv_cache_memory_bytes=8 * 1024**3,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    lora = LoRARequest(
        f"fixed_checkpoint{args.checkpoint}", args.checkpoint, str(args.adapter)
    )
    with full_remove_menu():
        warm = render_chat(
            tokenizer,
            build_messages(
                Solver(args.targets[0], initial[0]), turns_remaining=horizon
            ),
            add_generation_prompt=True,
        )
    engine.generate(
        [warm] * 4,
        SamplingParams(
            n=24, max_tokens=24, temperature=1, top_p=1, top_k=-1, seed=shard
        ),
        lora_request=lora,
        use_tqdm=False,
    )
    atomic(session / "ready" / f"shard{shard}.json", {"time": time.time()})
    wait_for(
        [session / "ready" / f"shard{i}.json" for i in range(shards)],
        session,
        min(time.time() + 1800, deadline),
    )
    wb = None
    if shard == 0 and args.wandb:
        import wandb

        wb = wandb.init(
            project=args.project,
            name=args.run_name,
            config={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        )
        wb.define_metric("progress/target_n")
        wb.define_metric("*", step_metric="progress/target_n")
    try:
        for position, n in enumerate(args.targets):
            if (out / "shared" / f"n_{n}.json").exists():
                continue
            window_path = session / "windows" / f"n_{n}.json"
            seeds_path = session / "seeds" / f"n_{n}.json"
            previous = None
            if shard == 0:
                previous = (
                    initial
                    if position == 0
                    else json.loads(
                        (
                            out / "shared" / f"n_{args.targets[position - 1]}.json"
                        ).read_text()
                    )["sets"]
                )
                if position:
                    for intermediate in range(args.targets[position - 1] + 1, n):
                        old = json.loads(
                            (args.bridges / f"n_{intermediate}.json").read_text()
                        )["sets"]
                        previous = best_union(
                            previous, augment(intermediate, previous), old
                        )
                seeds = augment(n, previous)
                if not seeds or not all(is_valid(s, n) for s in seeds):
                    raise ValueError("infeasible augmented seeds")
                atomic(
                    seeds_path,
                    {
                        "sets": seeds,
                        "predecessor_best_size": max(map(len, previous)),
                        "augmentation_best_size": max(map(len, seeds)),
                    },
                )
                window = dynamic_window(
                    time.time() + 5,
                    deadline,
                    args.seconds_per_n,
                    args.accept_partial_tail,
                )
                if (out / "STOP_EVAL").exists() or shutil.disk_usage(
                    out
                ).free < args.free_gib * 1024**3:
                    window["run"] = False
                atomic(window_path, window)
            wait_for([seeds_path, window_path], session, deadline)
            window = json.loads(window_path.read_text())
            if not window["run"]:
                break
            seed_info = json.loads(seeds_path.read_text())
            seeds = seed_info["sets"]
            known = get_optimal_size(n)
            reference = int(known if known is not None else get_optimal_size(211))
            order = seed_order(len(seeds), base_seed + shard * 7919, n)
            target = session / f"shard{shard}" / f"n_{n}"
            target.mkdir(parents=True, exist_ok=True)
            progress = dict(
                n=n,
                shard=shard,
                batches=0,
                trees_run=0,
                best_sets=best_union(seeds),
                search_seconds=0.0,
                generated_tokens=0,
                partial_trees=0,
                window_start_epoch=window["start_epoch"],
                window_end_epoch=window["end_epoch"],
                full_window_completed=window["full_window_completed"],
                known_optimal_size=known,
                normalization_reference_size=reference,
            )
            atomic(target / "progress.json", progress)
            while time.time() < window["start_epoch"]:
                time.sleep(min(0.5, window["start_epoch"] - time.time()))
            while time.time() < window["end_epoch"]:
                if shutil.disk_usage(out).free < args.free_gib * 1024**3:
                    raise RuntimeError("low disk space; preserving partial traces")
                if list(session.glob("failure_*.json")):
                    raise RuntimeError("peer evaluation shard failed")
                selected = seeds_for_trees(seeds, order, progress["trees_run"], 4)
                tasks = [
                    (
                        {
                            "cohort": f"chain_{n}",
                            "index": progress["trees_run"] + i,
                            "n": n,
                            "state": seed,
                            "optimal": reference,
                            "steps_remaining": horizon,
                        },
                        base_seed + shard * 1000003 + progress["trees_run"] + i,
                    )
                    for i, seed in enumerate(selected)
                ]
                trace_path = (
                    target / "traces" / f"batch_{progress['batches']:06d}.jsonl.gz"
                )
                trace_path.parent.mkdir(exist_ok=True)
                trace_tmp = trace_path.with_suffix(".tmp")
                with gzip.open(trace_tmp, "wt") as trace:
                    batch = run_batch(
                        engine,
                        tokenizer,
                        lora,
                        tasks,
                        config,
                        deadline_epoch=window["end_epoch"],
                        capture=True,
                        trace=trace,
                        snapshot_dir=target
                        / "live_checkpoints"
                        / f"batch_{progress['batches']:06d}",
                        snapshot_interval=120,
                        max_model_len=4096,
                        require_all_remove_candidates=True,
                    )
                trace_tmp.replace(trace_path)
                results = batch["roots"]
                dumps = [row.pop("full_tree") for row in results]
                path = target / f"batch_{progress['batches']:06d}.jsonl.gz"
                temporary = path.with_suffix(".tmp")
                with gzip.open(temporary, "wt") as handle:
                    for row, tree in zip(results, dumps, strict=True):
                        row.update(
                            known_optimal_size=known,
                            normalization_reference_size=reference,
                            optimality_metrics_valid=known is not None,
                        )
                        if known is None:
                            row.update(
                                reference_gap=row["gap"],
                                reference_reached=row["target_reached"],
                                gap=None,
                                target_reached=None,
                            )
                        if not all(is_valid(s, n) for s in row["best_sets"]):
                            raise ValueError("search returned an infeasible witness")
                        handle.write(
                            json.dumps(
                                {"result": row, "full_tree": tree}, allow_nan=False
                            )
                            + "\n"
                        )
                temporary.replace(path)
                progress["best_sets"] = best_union(
                    progress["best_sets"],
                    [s for row in results for s in row["best_sets"]],
                )
                progress["batches"] += 1
                progress["trees_run"] += len(results)
                progress["search_seconds"] += batch["seconds"]
                progress["generated_tokens"] += batch["generated_tokens"]
                progress["partial_trees"] += sum(
                    t["stop_reason"] == "walltime_budget" for t in dumps
                )
                progress.update(
                    updated_at=time.time(), best_size=len(progress["best_sets"][0])
                )
                atomic(target / "progress.json", progress)
                print(
                    f"CHAIN_BATCH shard={shard} n={n} trees={progress['trees_run']} best={progress['best_size']}",
                    flush=True,
                )
            atomic(target / "done.json", progress)
            done = [
                session / f"shard{i}" / f"n_{n}" / "done.json" for i in range(shards)
            ]
            wait_for(done, session, min(window["end_epoch"] + 300, deadline + 300))
            merged = (
                out
                / ("shared" if window["full_window_completed"] else "partial")
                / f"n_{n}.json"
            )
            if shard == 0:
                records = [json.loads(p.read_text()) for p in done]
                best = best_union(previous, *[r["best_sets"] for r in records])
                payload = dict(
                    n=n,
                    source_n=n - 1,
                    sets=best,
                    best_size=len(best[0]),
                    target_size=known or 0,
                    **{k: v for k, v in seed_info.items() if k != "sets"},
                    known_optimal_size=known,
                    normalization_reference_size=reference,
                    optimality_metrics_valid=known is not None,
                    full_window_completed=window["full_window_completed"],
                    model_improved_over_augmentation=len(best[0])
                    > seed_info["augmentation_best_size"],
                    trees_run=sum(r["trees_run"] for r in records),
                    partial_trees=sum(r["partial_trees"] for r in records),
                    window_start_epoch=window["start_epoch"],
                    window_end_epoch=window["end_epoch"],
                    seconds_per_n=window["end_epoch"] - window["start_epoch"],
                    shards=records,
                    nominal_seconds_per_n=args.seconds_per_n,
                    completed_at=time.time(),
                    session=session.name,
                )
                atomic(merged, payload)
                complete = [
                    json.loads(p.read_text())
                    for p in sorted((out / "shared").glob("n_*.json"))
                ]
                partial = [
                    json.loads(p.read_text())
                    for p in sorted((out / "partial").glob("n_*.json"))
                ]
                atomic(
                    out / "global_best_sets.json",
                    {str(r["n"]): r["sets"] for r in complete},
                )
                atomic(
                    out / "summary.json",
                    {
                        "checkpoint": args.checkpoint,
                        "completed_targets": sorted(r["n"] for r in complete),
                        "targets": {
                            str(r["n"]): {
                                k: v
                                for k, v in r.items()
                                if k not in {"sets", "shards"}
                            }
                            for r in complete
                        },
                        "partial_targets": {
                            str(r["n"]): {
                                k: v
                                for k, v in r.items()
                                if k not in {"sets", "shards"}
                            }
                            for r in partial
                        },
                    },
                )
                if wb:
                    wb.log(
                        {
                            "progress/target_n": n,
                            "chain/best_size": len(best[0]),
                            "chain/target_size": known or 0,
                            "chain/full_window_completed": int(
                                window["full_window_completed"]
                            ),
                            "chain/model_improved_over_augmentation": int(
                                payload["model_improved_over_augmentation"]
                            ),
                            "chain/trees_run": payload["trees_run"],
                            "chain/seconds_per_n": payload["seconds_per_n"],
                        }
                    )
            wait_for([merged], session, min(window["end_epoch"] + 300, deadline + 300))
            if not window["full_window_completed"]:
                break
        atomic(session / f"shard{shard}" / "completed.json", {"time": time.time()})
    finally:
        if wb is not None:
            wb.finish()
