"""Evaluate a fixed adapter with 8 GPU shards and sequential timed targets."""

import argparse
import os
import re
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "adapter", "seeds", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--targets", type=int, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--bridges", type=Path, help="prior n_N.json results for skipped targets"
    )
    parser.add_argument("--seconds-per-n", type=float, default=10800)
    parser.add_argument(
        "--deadline", type=float, help="allocation end, Unix seconds; reserves 300s"
    )
    parser.add_argument("--accept-partial-tail", action="store_true")
    parser.add_argument(
        "--session", default="run", help="new name for each launch/resume"
    )
    parser.add_argument("--free-gib", type=float, default=20)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--project", default="llmcosolver_tree_murphy")
    parser.add_argument("--run-name", default="gemma4-ssset-eval")
    args = parser.parse_args()
    if args.targets != sorted(set(args.targets)) or args.targets[0] < 2:
        parser.error("targets must be unique increasing integers >= 2")
    if (
        any(b > a + 1 for a, b in zip(args.targets, args.targets[1:]))
        and args.bridges is None
    ):
        parser.error("skipped targets require --bridges with prior successful results")
    if args.seconds_per_n <= 0 or args.checkpoint < 1:
        parser.error("seconds-per-n and checkpoint must be positive")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.session):
        parser.error(
            "session must contain only letters, numbers, underscores and hyphens"
        )
    shard, shards = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    if shards != 8:
        parser.error("this preset requires 8 distributed ranks")
    from .chain import atomic, wait_for, worker

    session = args.output / "sessions" / args.session
    if shard == 0:
        session.mkdir(parents=True, exist_ok=False)
        atomic(
            session / "launch.json",
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
    wait_for([session / "launch.json"], session, time.time() + 120)
    try:
        worker(args, shard, shards, session)
    except BaseException as exc:
        atomic(
            session / f"failure_{shard}.json", {"error": repr(exc), "time": time.time()}
        )
        raise


if __name__ == "__main__":
    main()
