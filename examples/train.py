"""Local-model2RL+1IL example; launch with torchrun for replicated multi-GPU use.

Uses only training-split records. No allocations or downloads are requested.
"""

import argparse
import json
import os
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--roots-per-rank", type=int, default=4)
    parser.add_argument("--expansions", type=int, default=960)
    parser.add_argument("--horizon", type=int, default=192)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Import a module registering additional extremal problems",
    )
    args = parser.parse_args()
    import importlib

    for module in args.plugin:
        importlib.import_module(module)
    import torch
    import torch.distributed as dist
    from extremal import ConstructionEnv
    from llmcosolver import SearchConfig
    from llmcosolver.backends import TransformersPolicy
    from llmcosolver.data import (
        cycling_records,
        load_pool,
        expert_examples,
    )
    from llmcosolver.models import load_lora
    from llmcosolver.training import Trainer

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl" if device != "cpu" else "gloo")
    torch.manual_seed(17)
    model, tokenizer = load_lora(args.model, adapter_path=args.adapter, device=device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-6
    )
    policy = TransformersPolicy(model, tokenizer, context=args.context)
    trainer = Trainer(
        model,
        optimizer,
        policy,
        tokenizer=tokenizer,
        search_config=SearchConfig(horizon=args.horizon, expansions=args.expansions),
    )
    if args.resume:
        trainer.load(args.resume)
    identity = {
        "world_size": world,
        "roots_per_rank": args.roots_per_rank,
    }
    if args.resume:
        if any(trainer.data_state.get(k) != v for k, v in identity.items()):
            raise ValueError("sharding configuration changed across resume")
        position = trainer.data_state["global_rows"]
    else:
        position = 0
    iterator = cycling_records(args.dataset, position)

    def next_local():
        for _ in range(1000000):
            position, row = next(iterator)
            owner = position % world
            if owner == rank:
                return row
        raise RuntimeError("unable to shard dataset")

    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for _ in range(args.rounds):
            environments = []
            experts = []
            for _ in range(args.roots_per_rank):
                row = next_local()
                pool = load_pool(args.dataset, row["pool_id"])
                env = ConstructionEnv(pool, horizon=args.horizon)
                env.reset(options={"selected": row["initial"]})
                environments.append(env)
                experts.extend(expert_examples(tokenizer, pool, row))
            if not experts:
                raise ValueError("empty expert batch")
            experts = random.Random(17 + trainer.round * 100003 + rank).choices(
                experts, k=64
            )
            metrics = trainer.step(environments, experts=experts)
            trainer.data_state = {
                **identity,
                "global_rows": trainer.round * args.roots_per_rank * world,
            }
            if rank == 0:
                with (args.output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics) + "\n")
                print(
                    json.dumps({"round": trainer.round, "updates": metrics["updates"]}),
                    flush=True,
                )
            trainer.save(args.output / "latest.pt")
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
