"""Balanced one-move rule demonstrations, without optimal witnesses or answer targets."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from llmcosolver.ssset.domain.action import ADD, DONE, REMOVE, Action
from llmcosolver.ssset.domain.prompt import build_messages
from llmcosolver.ssset.domain.solver import Solver

from .sft import _action_json, _visible_ids, replay_validate


def example(job: tuple[int, tuple[int, ...], str]) -> dict:
    seed, ns, kind = job
    rng = random.Random(seed)
    for _ in range(200):
        n = rng.choice(ns)
        solver = Solver(n)
        limit = n if kind == DONE else rng.randrange(min(n, 24) + 1)
        for _ in range(limit):
            options = solver.add_options()
            if not options:
                break
            solver.add(rng.choice(options))
        if kind == ADD and not solver.add_options():
            continue
        if kind == REMOVE and not solver.remove_options():
            continue
        turns = rng.randint(8, 40)
        messages = build_messages(solver, turns_remaining=turns)
        if kind == DONE:
            action = Action(DONE)
        else:
            section = "ADD_CANDIDATES" if kind == ADD else "REMOVE_CANDIDATES"
            stop = "REMOVE_CANDIDATES" if kind == ADD else "DONE allowed:"
            ids = sorted(_visible_ids(messages[1]["content"], section, stop))
            action = Action(kind, rng.choice(ids))
        return {
            "n": n,
            "state": solver.current,
            "turns_remaining": turns,
            "demonstrated_kind": kind,
            "messages": [
                *messages,
                {"role": "assistant", "content": _action_json(action)},
            ],
        }
    raise RuntimeError(f"Could not sample a legal {kind} demonstration")


def build(count: int, ns: tuple[int, ...], seed: int, workers: int) -> list[dict]:
    jobs = [(seed + 1009 * i, ns, (ADD, REMOVE, DONE)[i % 3]) for i in range(count)]
    if workers <= 1:
        rows = list(map(example, jobs))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = list(pool.map(example, jobs, chunksize=8))
    seen = set()
    unique = []
    for row in rows:
        key = (
            row["n"],
            tuple(row["state"]),
            row["turns_remaining"],
            row["demonstrated_kind"],
        )
        if key not in seen:
            seen.add(key)
            unique.append(row)
    replay_validate([row["messages"] for row in unique])
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train_rows", type=int, default=1536)
    parser.add_argument("--val_rows", type=int, default=192)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError(f"Refusing to overwrite dataset: {args.out}")
    args.out.mkdir(parents=True)
    metadata = {
        "seed": args.seed,
        "purpose": "one-step format and legality, no optimal witnesses",
    }
    for split, count in (("train", args.train_rows), ("val", args.val_rows)):
        ns = tuple(n for n in range(5, 121) if (n % 8 == 0) == (split == "val"))
        rows = build(
            count, ns, args.seed + (10000000 if split == "val" else 0), args.workers
        )
        pq.write_table(pa.Table.from_pylist(rows), args.out / f"{split}.parquet")
        metadata[split] = {
            "rows": len(rows),
            "ns": ns,
            "kind_counts": dict(Counter(r["demonstrated_kind"] for r in rows)),
        }
        print(f"RULE_DATA {split}: {metadata[split]}", flush=True)
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
