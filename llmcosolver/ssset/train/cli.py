"""Run the compatible 8-rank RL preset with explicit model and data paths."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from ..preset import configure_runtime, training_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "roots", "repair", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--run-name", default="gemma4-ssset")
    parser.add_argument("--project", default="llmcosolver_tree_murphy")
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    if args.fresh and args.resume_from:
        parser.error("--fresh and --resume-from are mutually exclusive")
    configs = training_config(
        args.model,
        args.roots,
        args.repair,
        args.output,
        steps=args.steps,
        resume=not args.fresh,
        resume_from=args.resume_from,
        wandb=args.wandb,
        run_name=args.run_name,
        project=args.project,
    )
    if args.config_only:
        print(
            json.dumps(
                {k: asdict(v) for k, v in configs.items()}, default=str, indent=2
            )
        )
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        parser.error("this preset requires 8 distributed ranks")
    if args.resume_from and not all(
        (args.resume_from / name).is_file()
        for name in (
            "train_step.json",
            "optimizer.pt",
            "lora_adapter/adapter_model.safetensors",
        )
    ):
        parser.error(
            "--resume-from must contain train_step.json, optimizer.pt and lora_adapter/"
        )
    configure_runtime()
    from .trainer import TreeGrpoTrainer

    TreeGrpoTrainer(**configs).train()


if __name__ == "__main__":
    main()
