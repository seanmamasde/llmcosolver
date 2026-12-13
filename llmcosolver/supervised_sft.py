"""Single-action supervised LoRA training with exact validation and online W&B."""

import argparse
import gzip
import hashlib
import importlib
import json
import os
import random
import signal
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from .api import SearchConfig
from .backends import stop_ids
from .learning import LossConfig, action_logprobs, encode_teacher
from .models import load_lora
from .training import TrainConfig, Trainer


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def rows_for(directory, split):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / f"{split}.jsonl.gz"
    entry = manifest["splits"][split]
    expected = entry.get("actions_sha256", entry.get("sha256"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("SFT split checksum differs")
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def evaluation_splits(cfg):
    splits = cfg.get("evaluation_splits", ["validation", "ood"])
    if not isinstance(splits, list) or not splits or len(set(splits)) != len(splits) or any(s not in ("validation", "ood") for s in splits):
        raise ValueError("choose distinct held-out action splits for SFT evaluation")
    return splits


def encode_row(tokenizer, row, context, new_tokens):
    item = encode_teacher(tokenizer, row["messages"][:-1], row["messages"][-1]["content"])
    if tokenizer.eos_token_id is None:
        raise ValueError("SFT needs an explicit EOS token")
    item = replace(item, token_ids=(*item.token_ids, int(tokenizer.eos_token_id)))
    if len(item.token_ids) > new_tokens or len(item.prompt_ids)+len(item.token_ids) > context:
        raise ValueError(f"SFT example exceeds context/action budget: {len(item.prompt_ids)}/{len(item.token_ids)}")
    return item


def validate_rows(rows, make_env):
    for row in rows:
        env = make_env(row)
        action = env.parse_action(row["messages"][-1]["content"])
        if action is None or not env.is_legal(action):
            raise ValueError("invalid SFT demonstration")
        if env.messages() != row["messages"][:-1]:
            raise ValueError("SFT prompt differs from the environment contract")


def evaluate(model, tokenizer, splits, make_env, cfg, step, out, rank, world):
    import torch
    import torch.distributed as dist

    model.eval()
    device = next(model.parameters()).device
    eos = sorted(stop_ids(model, tokenizer) | {int(tokenizer.eos_token_id)})
    metrics = {}
    records = []
    retained = [] if cfg.get("probe", {}).get("retain_traces") else None
    for split, rows in splits.items():
        selected = rows[:cfg.get("eval_loss_samples", 64)]
        total = torch.zeros(3, dtype=torch.float64, device=device)
        with torch.no_grad():
            for row in selected[rank::world]:
                item = encode_row(tokenizer, row, cfg["context"], cfg["new_tokens"])
                logp = action_logprobs(model, [item], tokenizer.pad_token_id)
                total += torch.tensor([-float(logp.sum()), len(item.token_ids), 1], dtype=torch.float64, device=device)
                if retained is not None:
                    retained.append(dict(event="teacher_likelihood", split=split, row=row,
                        prompt_ids=item.prompt_ids, target_token_ids=item.token_ids, logprobs=logp.tolist()))
        if dist.is_initialized():
            dist.all_reduce(total)
        metrics[f"{split}/action_eos_ce"] = float(total[0]/total[1].clamp_min(1))
        metrics[f"{split}/loss_examples"] = int(total[2])
        counts = torch.zeros(9, dtype=torch.float64, device=device)
        sample_rows = rows[:cfg.get("eval_generate_samples", 16)]
        for index in range(rank, len(sample_rows), world):
            row = sample_rows[index]
            item = encode_row(tokenizer, row, cfg["context"], cfg["new_tokens"])
            ids = torch.tensor([item.prompt_ids], device=device)
            with torch.no_grad():
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=cfg["new_tokens"], do_sample=False, use_cache=True,
                    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
            text = tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True).strip()
            try:
                strict = isinstance(json.loads(text), dict)
            except ValueError:
                strict = False
            env = make_env(row)
            parsed = env.parse_action(text) if strict else None
            legal = parsed is not None and env.is_legal(parsed)
            kind = env.action_dict(parsed).get("action") if parsed is not None else None
            counts[0] += 1
            counts[1] += int(strict)
            counts[2] += int(parsed is not None)
            counts[3] += int(legal)
            counts[4] += int(kind == "ADD")
            counts[5] += int(kind == "ADD" and legal)
            counts[6] += int(kind == "REMOVE")
            counts[7] += int(kind in ("STOP", "DONE"))
            counts[8] += int(kind == row["kind"])
            records.append(dict(split=split, example_id=row["example_id"], parameters=row["parameters"],
                                demonstrated_kind=row["kind"], output=text, strict_json=strict, legal=legal))
            if retained is not None:
                retained.append(dict(event="greedy_generation", row=row,
                    prompt_ids=item.prompt_ids, response_token_ids=generated[0, ids.shape[1]:].tolist(),
                    stop_ids=eos, do_sample=False, max_new_tokens=cfg["new_tokens"], **records[-1]))
        if dist.is_initialized():
            dist.all_reduce(counts)
        denominator = max(1, int(counts[0]))
        metrics.update({f"{split}/generated_examples": int(counts[0]),
                        f"{split}/strict_json_fraction": float(counts[1]/denominator),
                        f"{split}/schema_fraction": float(counts[2]/denominator),
                        f"{split}/legal_action_fraction": float(counts[3]/denominator),
                        f"{split}/generated_add": int(counts[4]), f"{split}/legal_add": int(counts[5]),
                        f"{split}/generated_remove": int(counts[6]), f"{split}/generated_stop": int(counts[7]),
                        f"{split}/demonstrated_kind_fraction": float(counts[8]/denominator)})
    atomic_json(out / "validation" / f"step_{step:06d}_rank{rank}.json", records)
    if retained is not None:
        atomic_json(out / "validation/history" / f"step_{step:06d}_rank{rank}_{time.time_ns()}.json",
                    dict(round=step, rank=rank, world_size=world, records=retained, metrics=metrics))
    return metrics


def train(cfg):
    import torch
    import torch.distributed as dist

    rank, world, local = (int(os.environ.get(key, default)) for key, default in
                          (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    module, name = cfg["environment_factory"].split(":")
    make_env = getattr(importlib.import_module(module), name)
    manifest_path = Path(cfg["data"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    eval_splits = evaluation_splits(cfg)
    identity = dict(dataset_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    model=cfg["model"], world_size=world, context=cfg["context"], new_tokens=cfg["new_tokens"],
                    seed=cfg["seed"], examples_per_rank=cfg["examples_per_rank"], lr=cfg["lr"],
                    environment_factory=cfg["environment_factory"], target_tokens="action_JSON_plus_one_EOS",
                    model_revision=cfg["model_revision"], dataset_manifest=manifest)
    if "evaluation_splits" in cfg:
        identity["evaluation_splits"] = eval_splits
    all_rows = {split: rows_for(cfg["data"], split) for split in ("train", *eval_splits)}
    # Data were exactly replayed during generation; validate independent samples again.
    for rows in all_rows.values():
        validate_rows(rows[rank:rank+8], make_env)
    random.Random(cfg["seed"]).shuffle(all_rows["train"])
    global_batch = world*cfg["examples_per_rank"]
    maximum = min(cfg["max_steps"], len(all_rows["train"])//global_batch)
    if maximum < 1:
        raise ValueError("not enough SFT examples for one global batch")
    logger = None
    if rank == 0 and cfg.get("track_online", True):
        import wandb

        logger = wandb.init(project=cfg["wandb_project"], entity=cfg["wandb_entity"], name=cfg["run_name"],
                            id=cfg["wandb_id"], resume="allow", mode="online", dir=str(out),
                            config={**cfg, "effective_max_steps": maximum, "global_examples_per_step": global_batch,
                                    "dataset_manifest": manifest, "loss": "global action+EOS token-mean CE; no PPO"})
        if logger.offline:
            raise RuntimeError("online W&B tracking was requested")
        logger.define_metric("sft/step")
        logger.define_metric("*", step_metric="sft/step")
        atomic_json(out / "wandb_run.json", dict(id=logger.id, url=logger.url, project=logger.project, entity=logger.entity))
        logger.log({"sft/step": 0, "status/model_loading": 1})
        print("WANDB_RUN", logger.url, flush=True)
    torch.manual_seed(cfg["seed"])
    model, tokenizer = load_lora(cfg["model"], device=f"cuda:{local}")
    print(f"SFT_PHASE rank={rank} model_loaded", flush=True)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Validate every token budget before an update; no examples are silently truncated.
    token_lengths = []
    for rows in all_rows.values():
        for row in rows:
            item = encode_row(tokenizer, row, cfg["context"], cfg["new_tokens"])
            token_lengths.append(len(item.prompt_ids)+len(item.token_ids))
    params = [p for _, p in sorted(model.named_parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
    trainer = Trainer(model, optimizer, None, tokenizer=tokenizer,
                      search_config=SearchConfig(horizon=192),
                      loss_config=LossConfig(kl=0, imitation=1, microbatch=1),
                      train_config=TrainConfig(rl_updates=0, expert_updates=1, seed=cfg["seed"], expert_train_mode=True))
    trainer.data_state = {**identity, "eos_token_id": tokenizer.eos_token_id}
    print(f"SFT_PHASE rank={rank} distributed_state_synchronized", flush=True)
    if cfg.get("resume"):
        expected = trainer.data_state
        trainer.load(cfg["resume"])
        if trainer.data_state != expected:
            raise ValueError("SFT resume data/model/protocol identity differs")
    if rank == 0:
        atomic_json(out / "effective_config.json", {**cfg, **identity, "max_sequence_tokens": max(token_lengths),
                    "trainable_parameters": sum(p.numel() for p in params), "effective_max_steps": maximum})
        tokenizer.save_pretrained(out / "tokenizer")
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    started = time.time()

    def log(step, metrics):
        if rank == 0:
            payload = {"sft/step": step, "time": time.time(), **metrics}
            with (out / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(payload, allow_nan=False)+"\n")
            if logger is not None:
                logger.log(payload)
            atomic_json(out / "progress.json", dict(step=step, max_steps=maximum, world_size=world,
                        examples_seen=step*global_batch, started_at=started, updated_at=time.time(),
                        wandb_url=logger.url if logger is not None else None, status="training", metrics=metrics))

    try:
        print(f"SFT_PHASE rank={rank} initial_validation", flush=True)
        metrics = evaluate(model, tokenizer, {s: all_rows[s] for s in eval_splits},
                           make_env, cfg, trainer.round, out, rank, world)
        log(trainer.round, metrics)
        trainer.save(out / "latest.pt")
        for step in range(trainer.round+1, maximum+1):
            should_stop = torch.tensor(int(stopped or (out/"STOP_SFT").exists() or time.time() >= cfg["deadline"]-cfg.get("shutdown_margin", 600)),
                                       device=f"cuda:{local}")
            if dist.is_initialized():
                dist.all_reduce(should_stop, op=dist.ReduceOp.MAX)
            if should_stop.item():
                break
            start = (step-1)*global_batch+rank*cfg["examples_per_rank"]
            examples = [encode_row(tokenizer, row, cfg["context"], cfg["new_tokens"])
                        for row in all_rows["train"][start:start+cfg["examples_per_rank"]]]
            tick = time.monotonic()
            result = trainer.step([], experts=examples)
            update = result["updates"][0]
            if update["policy_tokens"] != 0 or update["optimizer_steps"] != 1:
                raise AssertionError("SFT must contain exactly one imitation-only optimizer update")
            metrics = {"train/action_eos_ce": update["imitation_loss"], "train/gradient_norm": update["gradient_norm"],
                       "train/action_eos_tokens": update["imitation_tokens"], "train/update_seconds": time.monotonic()-tick,
                       "train/lr": cfg["lr"], "train/policy_tokens": update["policy_tokens"]}
            if step % cfg["eval_interval"] == 0 or step == maximum:
                metrics.update(evaluate(model, tokenizer, {s: all_rows[s] for s in eval_splits},
                                        make_env, cfg, step, out, rank, world))
            log(step, metrics)
            if rank == 0:
                print("SFT_UPDATE", json.dumps(dict(step=step, **metrics)), flush=True)
            if step == 1 or step % cfg["save_interval"] == 0 or step == maximum:
                trainer.save(out / "latest.pt")
        trainer.save(out / "latest.pt")
        if rank == 0:
            model.save_pretrained(out / "adapter", safe_serialization=True)
            tokenizer.save_pretrained(out / "adapter")
            atomic_json(out / "finished.json", dict(step=trainer.round, planned_steps=maximum,
                        completed=trainer.round == maximum, finished_at=time.time(), wandb_url=logger.url if logger is not None else None))
    finally:
        if logger is not None:
            logger.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    train(json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
