"""Bounded-disk distributed online RL using the generic search and loss contracts."""

import gc
from collections import Counter
from contextlib import contextmanager
from dataclasses import is_dataclass, replace
import hashlib
import importlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import signal
import socket
import stat
import time
from datetime import timedelta

from .api import SearchConfig
from .backends import stop_ids
from .learning import LossConfig
from .models import load_lora
from .rollout_process import SubprocessVllmPolicy, file_digest
from .search import SEARCH_SEMANTICS
from .search_probes import bind_probe_state, digest, evaluate_fixed_probes, probe_due
from .search_trace import capture_search, private_json
from .supervised_sft import atomic_json, encode_row, evaluate
from .training import TrainConfig, Trainer


def symbol(name):
    module, attribute = name.split(":")
    return getattr(importlib.import_module(module), attribute)


def stage_sft_base(cfg):
    """Merge on CPU once per node; never write a full model to shared storage."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    destination = Path(cfg["local_root"]) / "merged_sft"
    if not destination.resolve().is_relative_to(Path("/tmp")):
        raise ValueError("the reconstructible full model must be staged under node-local /tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(base_revision=cfg["model_revision"], base_path=cfg["model"],
                    base_config_sha256=file_digest(Path(cfg["model"]) / "config.json"),
                    adapter_sha256=file_digest(Path(cfg["sft_adapter"]) / "adapter_model.safetensors"),
                    adapter_config_sha256=file_digest(Path(cfg["sft_adapter"]) / "adapter_config.json"),
                    tokenizer_sha256=file_digest(Path(cfg["sft_adapter"]) / "tokenizer.json"),
                    chat_template_sha256=file_digest(Path(cfg["sft_adapter"]) / "chat_template.jinja"),
                    merge_dtype="bfloat16", merge="peft.safe_merge")
    ready = destination / "stage_manifest.json"
    if ready.exists():
        manifest = json.loads(ready.read_text())
        if manifest["identity"] != identity:
            raise ValueError("node-local staged model belongs to a different SFT initialization")
        for name, info in manifest["weights"].items():
            if (destination / name).stat().st_size != info["bytes"]:
                raise ValueError("incomplete staged model")
        return destination, manifest
    if shutil.disk_usage(destination.parent).free < 120*2**30:
        raise RuntimeError("insufficient node-local space for SFT merge")
    temporary = destination.with_name(destination.name+".building")
    temporary.mkdir(exist_ok=True)
    marker = temporary / "build_identity.json"
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError("in-progress staging belongs to a different model")
    atomic_json(marker, identity)
    config = AutoConfig.from_pretrained(cfg["model"], local_files_only=True)
    cls = AutoModelForCausalLM
    if config.model_type == "gemma4":
        from transformers import Gemma4ForConditionalGeneration
        cls = Gemma4ForConditionalGeneration
    base = cls.from_pretrained(cfg["model"], dtype=torch.bfloat16, local_files_only=True,
                               attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, cfg["sft_adapter"], is_trainable=False)
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(temporary, safe_serialization=True, max_shard_size="5GB")
    tokenizer = AutoTokenizer.from_pretrained(cfg["sft_adapter"], local_files_only=True)
    tokenizer.save_pretrained(temporary)
    weights = {p.name: dict(bytes=p.stat().st_size, sha256=file_digest(p))
               for p in sorted(temporary.glob("*.safetensors"))}
    manifest = dict(identity=identity, weights=weights)
    atomic_json(temporary / "stage_manifest.json", manifest)
    temporary.rename(destination)
    del merged, model, base
    gc.collect()
    return destination, manifest


def directory_bytes(path):
    total = 0
    for entry in Path(path).rglob("*"):
        try:
            info = entry.lstat()
        except FileNotFoundError:
            # Other ranks atomically rename temporary metrics/traces/checkpoints.
            continue
        if stat.S_ISREG(info.st_mode):
            total += info.st_size
    return total


def disk_metrics(cfg):
    shared = shutil.disk_usage(cfg["out"])
    local = shutil.disk_usage(cfg["local_root"])
    return {"disk/shared_free_gib": shared.free/2**30,
            "disk/shared_used_gib": shared.used/2**30,
            "disk/local_free_gib": local.free/2**30,
            "disk/run_gib": directory_bytes(cfg["out"])/2**30}


def disk_stop_reason(metrics, cfg):
    if metrics["disk/shared_free_gib"] < cfg["free_gib"]:
        return "shared_disk_reserve"
    if metrics["disk/local_free_gib"] < cfg["local_free_gib"]:
        return "local_disk_reserve"
    if metrics["disk/run_gib"] > cfg["max_run_gib"]:
        return "run_size_cap"
    return None


def checkpoint(trainer, tokenizer, out, rank):
    """Keep latest and one previous optimizer state; link before atomic replacement."""
    import torch.distributed as dist

    out = Path(out)
    if rank == 0 and (out / "latest.pt").exists():
        pending = out / "previous.pt.next"
        pending.unlink(missing_ok=True)
        os.link(out / "latest.pt", pending)
        pending.replace(out / "previous.pt")
    trainer.save(out / "latest.pt")
    if rank == 0:
        pending = out / "adapter.pending"
        trainer.model.save_pretrained(pending, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(pending)
        atomic_json(pending / "rl_state.json", dict(round=trainer.round, reference_id=trainer.reference_id))
        old = out / "adapter.previous"
        if old.exists():
            shutil.rmtree(old)
        if (out / "adapter").exists():
            (out / "adapter").rename(old)
        pending.rename(out / "adapter")
        if old.exists():
            shutil.rmtree(old)
        atomic_json(out / "checkpoint.json", dict(round=trainer.round, saved_at=time.time(),
                    path=str(out / "latest.pt"), bytes=(out / "latest.pt").stat().st_size,
                    pending_probe=trainer.pending_probe,
                    adam_steps=sorted({int(s["step"]) for s in trainer.optimizer.state.values() if "step" in s}),
                    adapter_sha256=file_digest(out / "adapter/adapter_model.safetensors")))
    if dist.is_initialized():
        dist.barrier()


def trace_summary(result):
    policy = [n for n in result.nodes if n.proposal and n.proposal.origin == "policy"]
    return dict(summary=result.summary(), nodes=result.trace(),
                 policy_nodes=len(policy), invalid_policy_nodes=sum(n.invalid for n in policy),
                 unknown_policy_nodes=sum(not n.advantage_ready for n in policy),
                 matched_policy_nodes=sum(n.advantage_ready for n in policy),
                 comparison_calls=dict(Counter(n.comparison_calls for n in policy if n.advantage_ready)),
                  nonzero_advantages=sum(abs(n.advantage) > 1e-8 for n in policy))


@contextmanager
def rollout_trace(directory, policy, env, *, cfg, identity, metadata, sample_seed, index, step, rank, world, archives):
    # The built-in matrix curricula already accept this standalone root through their row factories.
    limit = getattr(env, "max_points", None) or getattr(env, "max_lines", None)
    if limit and is_dataclass(env.state) and hasattr(env.state, "matrix") and hasattr(env.state, "best") and hasattr(env, "problem"):
        current = env.clone()
        current.state = replace(env.state, best=env.state.matrix)
        root = dict(parameters=env.problem.parameters(), solution=current.best_solution(), best_solution=env.best_solution(),
                    initial_size=env.state.initial_size, horizon=env.horizon, remaining=env.state.remaining,
                    pending=getattr(env.state, "pending", ()), max_points=limit,
                    seed=sample_seed)
        factory, loader = cfg["environment_factory"], "row"
    else:
        root = dict(config=cfg, sample_seed=sample_seed, index=index, metadata=metadata, curriculum_identity=identity)
        factory, loader = cfg["curriculum_factory"], "curriculum_sample"
    case = dict(id=f"round{step}-rank{rank}-root{index}", root=root, metadata=metadata, sample_seed=sample_seed)
    with capture_search(directory, policy, case=case, completed_round=step-1, rank=rank, world_size=world,
                        environment_factory=factory, root_loader=loader, curriculum_identity=identity,
                        rollout_round=step, round_seconds=cfg.get("round_seconds")) as trace:
        yield trace
    archives.append(trace.archive)


def archive_search(result, directory, round, root, *, trace=None):
    """Persist a verified improved witness and its replayable path, outside PPO."""
    if result.summary()["best_objective"] <= root["initial_size"]:
        return
    path = []
    node = result.best
    while node.parent is not None:
        path.append(dict(action=node.proposal.text, origin=node.proposal.origin,
                         remaining=node.parent.env.state.remaining))
        node = node.parent
    path.reverse()
    replay = result.root.env.clone()
    for move in path:
        if replay.state.remaining != move["remaining"]:
            raise ValueError("archived path budget differs")
        if replay.step(replay.parse_action(move["action"]))[-1]["invalid_action"]:
            raise ValueError("archived path failed exact replay")
    if replay.best_solution() != result.solution:
        raise ValueError("archived path does not reach the reported witness")
    key = digest([root, result.solution])
    destination = Path(directory) / f"{key}.json"
    if not destination.exists():
        try:
            private_json(destination, dict(round=round, root=root, root_observation=result.root.env.messages(),
                         path=path, on_policy=False, identity="exact_presentation", **result.summary(),
                         **({"trace": trace} if trace is not None else {})), replace=False)
        except FileExistsError:
            if not destination.is_file():
                raise


def restore_training(trainer, identity, cfg):
    """Prefer this continuation's checkpoint, otherwise read its immutable source."""
    path = Path(cfg["out"]) / "latest.pt"
    if not path.exists():
        if not cfg.get("resume"):
            trainer.data_state = identity
            return None
        path = Path(cfg["resume"])
        if cfg.get("resume_sha256") and file_digest(path) != cfg["resume_sha256"]:
            raise ValueError("resume source checkpoint checksum differs")
    trainer.load(path, migrate_search_from=cfg.get("migrate_search_from"))
    if trainer.data_state != identity:
        raise ValueError("RL resume data/model/behavior contract differs")
    return dict(source=str(path.resolve()), sha256=file_digest(path), round=trainer.round,
                adam_steps=sorted({int(s["step"]) for s in trainer.optimizer.state.values()}),
                search_semantics=SEARCH_SEMANTICS, search_migrations=trainer.search_migrations)


def train(cfg):
    import torch
    import torch.distributed as dist

    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    if world != len(cfg["nodes"])*cfg["gpus_per_node"]:
        raise ValueError("world size does not cover the configured allocations")
    out = Path(cfg["out"])
    local_root = Path(cfg["local_root"])
    local_root.mkdir(parents=True, exist_ok=True)
    placement = dict(rank=rank, local_rank=local, world_size=world, host=socket.gethostname(), pid=os.getpid(),
                     cgroup=Path("/proc/self/cgroup").read_text(), visible=os.environ["CUDA_VISIBLE_DEVICES"])
    if "step_extern" in placement["cgroup"] or "job_" not in placement["cgroup"]:
        raise RuntimeError("learner must be inside a normal allocation-owned GPU step")
    atomic_json(out / "placements" / f"rank{rank}.json", placement)
    logger = policy = None
    history = logging.getLogger("rl_metrics")
    history.setLevel(logging.INFO)
    handler = RotatingFileHandler(out / "metrics.jsonl", maxBytes=16*2**20, backupCount=1) if rank == 0 else None
    if handler:
        history.addHandler(handler)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    def phase(value, **extra):
        atomic_json(out / "workers" / f"rank{rank}.json", dict(rank=rank, phase=value, time=time.time(), **extra))
        print(f"RL_PHASE rank={rank} {value}", flush=True)

    def gather(value):
        values = [None]*world
        dist.all_gather_object(values, value)
        return values

    def log(step, metrics):
        if rank == 0:
            payload = {"rl/round": step, "time": time.time(), **metrics}
            history.info(json.dumps(payload, allow_nan=False))
            logger.log(payload)
            atomic_json(out / "progress.json", dict(round=step, time=time.time(), status="training",
                        world_size=world, wandb_url=logger.url, metrics=metrics))

    try:
        if rank == 0:
            import wandb
            continuing = bool(cfg.get("resume") or (out / "latest.pt").exists())
            logger = wandb.init(project=cfg["wandb_project"], entity=cfg["wandb_entity"], name=cfg["run_name"],
                id=cfg["wandb_id"], resume="must" if continuing else "allow", mode="online", dir=str(out), config=cfg)
            if logger.offline:
                raise RuntimeError("online W&B tracking is required")
            logger.define_metric("rl/round")
            logger.define_metric("*", step_metric="rl/round")
            for cohort, count in cfg.get("probe", {}).get("roots_per_split", {}).items():
                if count:
                    prefix = f"probe_{cohort}_fixed"
                    logger.define_metric(prefix+"/policy_completed_round")
                    logger.define_metric(prefix+"/*", step_metric=prefix+"/policy_completed_round", step_sync=False)
            atomic_json(out / "wandb_run.json", dict(id=logger.id, url=logger.url))
            logger.config.update({"current_allocation": {key: cfg[key] for key in
                                   ("out", "nodes", "gpus_per_node", "deadline", "shutdown_margin")}},
                                  allow_val_change=True)
            logger.config.update({"search_semantics": SEARCH_SEMANTICS}, allow_val_change=True)
            logger.log({"status/staging": 1})
            if cfg.get("baseline"):
                baseline = json.loads(Path(cfg["baseline"]).read_text())
                if baseline["search"] != cfg["search"]:
                    raise ValueError("baseline search budget differs from training probes")
                logger.config.update({"baseline_sha256": file_digest(cfg["baseline"]),
                                      "baseline_per_root_seconds": baseline.get("per_root_seconds"),
                                      "baseline_search_semantics": baseline.get("search_semantics", "turn_focus_final_credit_v1"),
                                      "baseline_same_search_semantics": baseline.get("search_semantics") == SEARCH_SEMANTICS},
                                     allow_val_change=True)
                if not logger.resumed:
                    logger.log({"rl/round": 0, **baseline["metrics"]})
            print("WANDB_RUN", logger.url, flush=True)
        phase("stage_sft_base")
        if local == 0:
            stage_sft_base(cfg)
        dist.barrier()
        model_path = local_root / "merged_sft"
        staged = json.loads((model_path / "stage_manifest.json").read_text())
        stage_id = hashlib.sha256(json.dumps(staged, sort_keys=True).encode()).hexdigest()
        if len(set(gather(stage_id))) != 1:
            raise ValueError("nodes reconstructed different SFT base weights")
        phase("data_loading")
        curriculum = symbol(cfg["curriculum_factory"])(cfg)
        identity = dict(stage_sha256=stage_id, curriculum=curriculum.identity, world_size=world,
                        context=cfg["context"], new_tokens=cfg["new_tokens"], seed=cfg["seed"], lr=cfg["lr"],
                        candidate_limit=cfg["candidate_limit"], roots_per_rank=cfg["roots_per_rank"],
                        expert_actions_per_rank=cfg["expert_actions_per_rank"],
                        sampling="temperature=1,top_p=1,top_k=all; generated action tokens excluding EOS",
                        expert_target="action_JSON_plus_one_EOS", reference="frozen_BF16_merged_EQL_SFT")
        phase("hf_model_loading")
        torch.manual_seed(cfg["seed"])
        model, tokenizer = load_lora(str(model_path), device=str(device))
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        params = [p for _, p in sorted(model.named_parameters()) if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
        trainer = Trainer(model, optimizer, None, tokenizer=tokenizer, reference_id=stage_id,
            search_config=SearchConfig(**cfg["search"]), loss_config=LossConfig(**cfg["loss"]),
            train_config=TrainConfig(**cfg["training"]))
        identity["stop_ids"] = sorted(stop_ids(model, tokenizer) | {int(tokenizer.eos_token_id)})
        identity = json.loads(json.dumps(identity))
        resumed = restore_training(trainer, identity, cfg)
        starting_round = trainer.round
        probe_options = cfg.get("probe")
        probe_manifest = None
        if probe_options:
            probe_manifest = curriculum.fixed_probes(probe_options)
            if cfg.get("baseline") and rank == 0:
                expected = {c["id"] for c in probe_manifest["cases"]}
                if {r["id"] for r in baseline["results"]} != expected:
                    raise ValueError("baseline roots/seeds differ from fixed probes")
            probe_manifest["rollout"] = {key: identity[key] for key in
                ("context", "new_tokens", "candidate_limit", "stop_ids", "sampling")}
            if len(set(gather(digest(probe_manifest)))) != 1:
                raise ValueError("ranks constructed different fixed probe suites")
            bind_probe_state(trainer, probe_manifest, probe_options, out, write=rank == 0)
            dist.barrier()
        elif trainer.evaluation_state:
            raise ValueError("this checkpoint has fixed probes; restore their configuration")
        if rank == 0:
            if resumed is not None:
                atomic_json(out / "resume.json", {**resumed, "loaded_at": time.time(), "world_size": world,
                            "reference_id": trainer.reference_id})
            atomic_json(out / "effective_config.json", {**cfg, "identity": identity,
                        "search_semantics": SEARCH_SEMANTICS, "search_migrations": trainer.search_migrations,
                        "evaluation_state": trainer.evaluation_state,
                        "stage_manifest": staged, "trainable_parameters": sum(p.numel() for p in params),
                        "retention": "latest.pt + previous.pt; one adapter; rotating summaries; permanent breakthrough trees; bounded logs"})
        gc.collect()
        torch.cuda.empty_cache()
        phase("inference_loading")
        policy = SubprocessVllmPolicy(cfg, model_path, tokenizer, local_root / f"rank{rank}", local, identity["stop_ids"])
        trainer.policy = policy
        policy.base_model_sha256 = stage_id
        placement["inference"] = policy.placement
        atomic_json(out / "placements" / f"rank{rank}.json", placement)
        dist.barrier()
        phase("initial_validation", round=trainer.round)
        metrics = evaluate(model, tokenizer, {s: curriculum.rows[s] for s in ("validation", "ood")},
                            symbol(cfg["environment_factory"]), cfg, trainer.round, out, rank, world)
        last_probe, since_probe, probe_total, train_total = None, 0.0, 0.0, 0.0
        if probe_due(trainer.round, probe_options, initial=True):
            phase("fixed_search_probe", round=trainer.round)
            metrics.update(evaluate_fixed_probes(model, policy, probe_manifest, symbol(cfg["environment_factory"]),
                probe_options, out, trainer.round, rank, world, cfg["deadline"]-cfg["shutdown_margin"]))
            last_probe = probe_total = metrics["timing/search_probe_seconds"]
        metrics.update(disk_metrics(cfg))
        log(trainer.round, metrics)
        if probe_options:
            checkpoint(trainer, tokenizer, out, rank)
        reason = "round_limit"
        for step in range(trainer.round+1, cfg["max_rounds"]+1):
            resources = disk_metrics(cfg)
            local_reason = disk_stop_reason(resources, cfg)
            if stopped or (out / "STOP_RL").exists():
                local_reason = "requested_stop"
            if time.time() >= cfg["deadline"]-cfg["shutdown_margin"]:
                local_reason = "allocation_deadline"
            reasons = gather(local_reason)
            if any(reasons):
                reason = next(r for r in reasons if r)
                break
            tick = time.monotonic()
            sample_seed = cfg["seed"]+step*100003+rank*997
            envs, expert_rows, roots = curriculum.sample(sample_seed)
            experts = [encode_row(tokenizer, row, cfg["context"], cfg["new_tokens"]) for row in expert_rows]
            traces, archives = [], []
            directory = out / "witnesses" / f"rank{rank}"
            def capture(index, env):
                return rollout_trace(directory / "trees", policy, env, cfg=cfg, identity=curriculum.identity,
                                     metadata=roots[index], sample_seed=sample_seed, index=index, step=step,
                                     rank=rank, world=world, archives=archives)
            trainer._trace_context = capture
            def retain(value):
                index = len(traces)
                summary = trace_summary(value)
                if archives[index] is not None:
                    summary["trace"] = archives[index]
                traces.append(summary)
                if cfg.get("archive_solutions"):
                    archive_search(value, directory, step, roots[index], trace=archives[index])
            phase("rollout_and_update", round=step, roots=roots)
            deadline = min(time.time()+cfg["round_seconds"], cfg["deadline"]-cfg["shutdown_margin"])
            result = trainer.step(envs, experts=experts, deadline=deadline, on_result=retain)
            if result["updates"][2]["optimizer_steps"] != 1:
                raise RuntimeError("expected a real expert update")
            if any(u["policy_tokens"] <= 0 for u in result["updates"][:2]) and not trainer.config.informative_only:
                raise RuntimeError("policy and expert token provenance contract failed")
            if result["updates"][2]["policy_tokens"]:
                raise RuntimeError("expert tokens entered PPO")
            summaries = gather(dict(rank=rank, roots=roots, samples=result["samples"], rollout=policy.stats,
                                    credit_evidence={key: sum(t[key] for t in traces) for key in
                                                     ("unknown_policy_nodes", "matched_policy_nodes")},
                                    adapter_sha256=policy.adapter_sha256,
                                    search=result["search"], seconds=time.monotonic()-tick))
            if len({v["adapter_sha256"] for v in summaries}) != 1:
                raise RuntimeError("ranks rolled out different adapter weights")
            private_json(out / "traces" / f"rank{rank}_slot{step % cfg['trace_slots']}.json",
                         dict(round=step, roots=roots, searches=traces, rollout=policy.stats))
            metrics = {f"update{i}/{k}": value for i, update in enumerate(result["updates"])
                       for k, value in update.items()}
            for key in ("raw_actions", "generated_tokens", "legal_actions", "add_actions", "legal_add", "remove_actions", "stop_actions", "plus_actions", "minus_actions"):
                metrics[f"rollout/{key}"] = sum(v["rollout"][key] for v in summaries)
            metrics.update({f"samples/{key}": sum(v["samples"][key] for v in summaries)
                        for key in ("policy_examples", "nonzero_advantages", "synthetic_examples")})
            metrics.update({f"samples/{key}": sum(v["credit_evidence"][key] for v in summaries)
                            for key in ("unknown_policy_nodes", "matched_policy_nodes")})
            gains = [r["best_objective"]-r["initial_objective"] for v in summaries for r in v["search"]]
            pairs = [(root, result) for worker in summaries
                     for root, result in zip(worker["roots"], worker["search"], strict=True)]
            for mode in sorted({root["root_mode"] for root, _ in pairs}):
                selected = [(root, result) for root, result in pairs if root["root_mode"] == mode]
                metrics[f"roots/{mode}_count"] = len(selected)
                metrics[f"roots/{mode}_mean_gain"] = sum(r["best_objective"]-root["initial_size"] for root, r in selected)/len(selected)
                metrics[f"roots/{mode}_target_reached"] = sum(r["best_objective"] >= root["source_size"] for root, r in selected)/len(selected)
            metrics["search/complete_fraction"] = sum(r["stop_reason"] != "walltime_budget" for _, r in pairs)/len(pairs)
            metrics["search/source_ratio_mean"] = sum(r["best_objective"]/root["source_size"] for root, r in pairs)/len(pairs)
            metrics.update({"train/round_seconds": max(v["seconds"] for v in summaries), "train/lr": cfg["lr"],
                "search/mean_gain": sum(gains)/len(gains), "search/improved_roots": sum(g > 0 for g in gains),
                "search/roots": len(gains), "rollout/legal_action_fraction": metrics["rollout/legal_actions"]/max(1, metrics["rollout/raw_actions"]),
                "rollout/legal_add_fraction": metrics["rollout/legal_add"]/max(1, metrics["rollout/add_actions"]),
                "rollout/logprob_max_mean_abs_error": max(v["rollout"]["logprob_mean_abs_error"] for v in summaries),
                "gpu/learner_peak_gib": torch.cuda.max_memory_allocated()/2**30})
            if step % cfg["eval_interval"] == 0:
                phase("validation", round=step)
                metrics.update(evaluate(model, tokenizer, {s: curriculum.rows[s] for s in ("validation", "ood")},
                                        symbol(cfg["environment_factory"]), cfg, step, out, rank, world))
                # Keep only current and initial validation samples, not unbounded per-round files.
                for path in (out / "validation").glob(f"step_*_rank{rank}.json"):
                    if path.name not in {f"step_{step:06d}_rank{rank}.json", f"step_000000_rank{rank}.json"}:
                        path.unlink()
            since_probe += metrics["train/round_seconds"]
            train_total += metrics["train/round_seconds"]
            probed = probe_due(step, probe_options, spent=since_probe, last=last_probe)
            if probed:
                phase("fixed_search_probe", round=step)
                metrics.update(evaluate_fixed_probes(model, policy, probe_manifest, symbol(cfg["environment_factory"]),
                    probe_options, out, step, rank, world, cfg["deadline"]-cfg["shutdown_margin"]))
                last_probe, since_probe = metrics["timing/search_probe_seconds"], 0.0
                probe_total += last_probe
            if probe_total:
                metrics["timing/probe_time_fraction"] = probe_total/(probe_total+train_total)
            resources = gather(disk_metrics(cfg))
            metrics.update(resources[0])
            metrics["disk/min_local_free_gib"] = min(v["disk/local_free_gib"] for v in resources)
            log(step, metrics)
            if rank == 0:
                atomic_json(out / "latest_round.json", dict(round=step, workers=summaries, updates=result["updates"]))
                print("RL_UPDATE", json.dumps(dict(round=step, **metrics)), flush=True)
            if step == starting_round+1 or step % cfg["save_interval"] == 0 or probed:
                phase("checkpoint", round=step)
                checkpoint(trainer, tokenizer, out, rank)
        phase("final_checkpoint", round=trainer.round, reason=reason)
        checkpoint(trainer, tokenizer, out, rank)
        if rank == 0:
            final = dict(round=trainer.round, reason=reason, finished_at=time.time(), wandb_url=logger.url,
                         resources=disk_metrics(cfg))
            atomic_json(out / "finished.json", final)
            atomic_json(out / "progress.json", {**final, "status": "stopped"})
    except BaseException:
        import traceback
        atomic_json(out / f"failure_rank{rank}.json", dict(time=time.time(), traceback=traceback.format_exc()))
        raise
    finally:
        if policy is not None:
            policy.close()
        if logger is not None:
            logger.finish()
        if handler:
            handler.close()
            history.removeHandler(handler)
        if dist.is_initialized():
            dist.destroy_process_group()
