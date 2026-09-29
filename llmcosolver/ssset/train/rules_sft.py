"""Short base-model rule warmup, gated by held-out JSON/legality and move coverage.

Targets are single legal actions, not witnesses or set sizes. Each training row
is used at most once. SFT also teaches EOS; RL still scores action tokens only.
The merged SFT model becomes RL's frozen base/reference.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pyarrow.parquet as pq
import torch
from accelerate import (
    Accelerator,
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
)
from accelerate.utils import gather_object

from llmcosolver.ssset.config import DistConfig, RolloutConfig, TrainConfig
from extremal.problems.salem_spencer.search.action import (
    ADD,
    DONE,
    REMOVE,
    Action,
    parse_action_json,
)
from extremal.problems.salem_spencer.search.env import TreeEnvState, legal_actions
from extremal.problems.salem_spencer.search.solver import Solver
from llmcosolver.ssset.train.checkpointing import (
    CheckpointContext,
    merge_and_save_hf,
    save_lora_adapter,
)
from llmcosolver.ssset.train.logging import TreeRunLogger
from llmcosolver.ssset.train.policy import model as policy
from llmcosolver.ssset.train.policy.loss import build_action_token_mask


def sft_tensors(tokenizer, messages):
    """Mask action JSON and its first EOS, but no prompt or role delimiters."""
    ids, mask = build_action_token_mask(
        tokenizer, messages[:-1], messages[-1]["content"]
    )
    positions = mask.nonzero().flatten()
    if not len(positions):
        raise ValueError("Empty SFT action span")
    end = int(positions[-1]) + 1
    eos_positions = (ids[end:] == tokenizer.eos_token_id).nonzero().flatten()
    if not len(eos_positions):
        raise ValueError("Rule SFT template must terminate assistant actions with EOS")
    mask[end + int(eos_positions[0])] = 1
    return ids, mask


def validate(accelerator, model, tokenizer, rows, limit: int, batch_size: int):
    """Check strict JSON and any legal action, not arbitrary demonstration-ID accuracy."""
    local = rows[:limit][accelerator.process_index :: accelerator.num_processes]
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.gradient_checkpointing_disable()
    counts = torch.zeros(6, dtype=torch.float64, device=accelerator.device)
    samples = []
    for start in range(0, len(local), batch_size):
        chunk = local[start : start + batch_size]
        outputs = policy.generate_actions(
            unwrapped,
            tokenizer,
            [row["messages"][:-1] for row in chunk],
            1,
            RolloutConfig(temperature=1.0, top_p=1.0, max_new_tokens=24),
        )
        for row, output in zip(chunk, outputs, strict=True):
            text = output[0].text
            try:
                strict = isinstance(json.loads(text), dict)
            except ValueError:
                strict = False
            action = parse_action_json(text)
            env = TreeEnvState(
                Solver(row["n"], row["state"]),
                row["n"],
                max(1, row["n"]),
                steps_remaining=row["turns_remaining"],
            )
            legal = (
                strict and isinstance(action, Action) and action in legal_actions(env)
            )
            counts[0] += int(strict)
            counts[1] += int(legal)
            counts[2] += 1
            if legal:
                counts[3 + (ADD, REMOVE, DONE).index(action.kind)] += 1
            samples.append(
                {
                    "n": row["n"],
                    "demonstrated_kind": row["demonstrated_kind"],
                    "output": text,
                    "strict_json": strict,
                    "legal": legal,
                }
            )
    totals = accelerator.gather(counts).reshape(-1, 6).sum(0).cpu().tolist()
    records = gather_object(samples) if accelerator.num_processes > 1 else samples
    count = max(1, totals[2])
    metrics = {
        "rules_sft/validation/strict_json_fraction": totals[0] / count,
        "rules_sft/validation/legal_action_fraction": totals[1] / count,
        "rules_sft/validation/samples_global": totals[2],
        **{
            f"rules_sft/validation/generated_{kind.lower()}_count": totals[3 + i]
            for i, kind in enumerate((ADD, REMOVE, DONE))
        },
    }
    ready = (
        totals[0] / count >= 0.95 and totals[1] / count >= 0.90 and min(totals[3:]) >= 2
    )
    metrics["rules_sft/validation/ready_for_rl"] = float(ready)
    unwrapped.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    return metrics, records, ready


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max_steps", type=int, default=160)
    parser.add_argument("--min_steps", type=int, default=32)
    parser.add_argument("--eval_interval", type=int, default=16)
    parser.add_argument("--val_samples", type=int, default=96)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run-name", default="gemma4-rules-sft")
    parser.add_argument("--wandb-project", default="llmcosolver_gemma4")
    args = parser.parse_args()
    train_rows = pq.read_table(args.data / "train.parquet").to_pylist()
    val_rows = pq.read_table(args.data / "val.parquet").to_pylist()
    if {row["n"] for row in train_rows} & {row["n"] for row in val_rows}:
        raise ValueError("Rule validation n values must be disjoint from training")
    random.Random(args.seed).shuffle(train_rows)
    accelerator = Accelerator(
        kwargs_handlers=[
            InitProcessGroupKwargs(timeout=timedelta(hours=2)),
            DistributedDataParallelKwargs(broadcast_buffers=False),
        ]
    )
    max_steps = min(args.max_steps, len(train_rows) // accelerator.num_processes)
    if max_steps < args.min_steps:
        raise ValueError(
            "Insufficient unique rule rows for the requested minimum updates"
        )
    torch.manual_seed(args.seed)
    cfg = TrainConfig(model_path=args.model)
    model, tokenizer = policy.load_policy(cfg)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    model, optimizer = accelerator.prepare(model, optimizer)
    ctx = CheckpointContext(accelerator, model, tokenizer, DistConfig(), optimizer)
    logger = TreeRunLogger(
        args.out / "metrics.jsonl",
        args.wandb_project,
        args.run_name,
        accelerator.is_main_process,
        args.wandb,
        step_metric="progress/sft_update",
    )
    logger.init(
        {
            **{
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            **asdict(cfg),
            "phase": "rules_sft",
            "max_unique_exposures": max_steps * accelerator.num_processes,
        }
    )
    ready = False
    final_step = 0
    try:
        baseline, records, initially_ready = validate(
            accelerator,
            model,
            tokenizer,
            val_rows,
            args.val_samples,
            args.val_batch_size,
        )
        logger.log(0, baseline)
        effective_min_steps = (
            min(args.min_steps, 8) if initially_ready else args.min_steps
        )
        if accelerator.is_main_process:
            (args.out / "validation_0000.json").write_text(
                json.dumps(records, indent=2)
            )
            print(
                f"RULE_SFT baseline={baseline} effective_min_steps={effective_min_steps}",
                flush=True,
            )
        for step in range(1, max_steps + 1):
            started = time.monotonic()
            row = train_rows[
                (step - 1) * accelerator.num_processes + accelerator.process_index
            ]
            ids, mask = sft_tensors(tokenizer, row["messages"])
            ids, mask = ids.to(accelerator.device), mask.to(accelerator.device)
            model.train()
            logp = policy.compute_logprobs(model, ids, mask)
            local_sum = -(logp * mask).sum()
            totals = (
                accelerator.gather(torch.stack([local_sum.detach(), mask.sum()]))
                .reshape(-1, 2)
                .sum(0)
            )
            if not torch.isfinite(totals).all():
                raise FloatingPointError("Non-finite rule SFT loss")
            loss = local_sum * accelerator.num_processes / totals[1]
            accelerator.backward(loss)
            norm = accelerator.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite rule SFT gradient")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            metrics = {
                "rules_sft/train/action_and_eos_ce_token_mean_global": float(
                    totals[0] / totals[1]
                ),
                "rules_sft/train/unique_examples_seen_global": float(
                    step * accelerator.num_processes
                ),
                "rules_sft/train/gradient_norm": float(norm),
                "rules_sft/train/update_seconds": time.monotonic() - started,
            }
            if (
                step % args.eval_interval == 0
                or step == effective_min_steps
                or step == max_steps
            ):
                val, records, ready = validate(
                    accelerator,
                    model,
                    tokenizer,
                    val_rows,
                    args.val_samples,
                    args.val_batch_size,
                )
                metrics.update(val)
                save_lora_adapter(ctx, args.out / f"step_{step:04d}")
                if accelerator.is_main_process:
                    (args.out / f"validation_{step:04d}.json").write_text(
                        json.dumps(records, indent=2)
                    )
            logger.log(step, metrics)
            if accelerator.is_main_process:
                print(
                    f"RULE_SFT step={step} ce={float(totals[0] / totals[1]):.4f} ready={ready}",
                    flush=True,
                )
            final_step = step
            if ready and step >= effective_min_steps:
                break
        if not ready:
            raise RuntimeError(
                "Rule gate not reached within the unique-example budget; RL was not launched"
            )
        merged = merge_and_save_hf(ctx, args.out / "merged", "5GB")
        if accelerator.is_main_process:
            (args.out / "ready.json").write_text(
                json.dumps(
                    {
                        "merged_model": str(merged),
                        "sft_steps": final_step,
                        "unique_examples_seen": final_step * accelerator.num_processes,
                        "validation": val,
                        "base_model": args.model,
                        "purpose": "single-step rules only",
                    },
                    indent=2,
                )
            )
            print(f"RULE_SFT_READY {merged}", flush=True)
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
