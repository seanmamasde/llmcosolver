"""Reproduce the offline Gemma4 SSSet rule, frontier-root and expert datasets."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from numbers import Integral
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from extremal import get_problem
from llmcosolver.ssset.data.rules import build as build_rules
from llmcosolver.ssset.domain.sizes import get_optimal_size
from llmcosolver.ssset.domain.solver import Solver
from llmcosolver.ssset.train.repair import build_repair, retime_repair, shape_key
from llmcosolver.ssset.train.roots import _root_horizon

ROOT_SCHEMA = pa.schema(
    {
        "n": pa.uint16(),
        "state": pa.list_(pa.uint16()),
        "optimal_size": pa.uint16(),
        "seed_size": pa.uint16(),
        "len": pa.uint16(),
        "cls": pa.string(),
        "required_removals": pa.int32(),
        "remaining_gap": pa.int32(),
        "shift": pa.uint16(),
        "source_k": pa.uint16(),
        "has_add": pa.bool_(),
    }
)
MESSAGE = pa.struct({"role": pa.string(), "content": pa.string()})
MOVE = pa.struct(
    {
        "messages": pa.list_(MESSAGE),
        "action": pa.string(),
        "value": pa.uint16(),
        "state": pa.list_(pa.uint16()),
        "remaining": pa.uint16(),
    }
)
REPAIR_SCHEMA = pa.schema(
    {
        "n": pa.uint16(),
        "root_index": pa.uint32(),
        "initial": pa.list_(pa.uint16()),
        "target": pa.list_(pa.uint16()),
        "horizon": pa.uint16(),
        "moves": pa.list_(MOVE),
    }
)
EXCLUSION_SCHEMA = pa.schema(
    {
        "n": pa.uint16(),
        "state": pa.list_(pa.uint16()),
        "root_index": pa.uint32(),
        "cohort": pa.string(),
    }
)


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"expected an integer, got {value!r}")
    return int(value)


def read_witnesses(path):
    """Read grouped public or legacy flat Parquet, preserving witness row order."""
    table = pq.read_table(path)
    grouped = "solutions" in table.column_names
    if "n" not in table.column_names or not (
        grouped or "elements" in table.column_names
    ):
        raise ValueError("expected n/solutions or n/elements witness columns")
    result, seen = defaultdict(list), set()
    for row in table.to_pylist():
        n = _integer(row["n"])
        expected = get_optimal_size(n)
        if n < 1 or expected is None:
            raise ValueError(f"no exact reference cardinality for n={n}")
        solutions = row["solutions"] if grouped else [row["elements"]]
        if not solutions:
            raise ValueError(f"empty witness group for n={n}")
        if "optimal_size" in row and _integer(row["optimal_size"]) != expected:
            raise ValueError(f"incorrect reference cardinality for n={n}")
        if "solution_count" in row and _integer(row["solution_count"]) != len(solutions):
            raise ValueError(f"incorrect solution count for n={n}")
        problem = get_problem("salem_spencer", n=n)
        for values in solutions:
            values = sorted(_integer(x) for x in values)
            if len(values) != expected or not problem.verify(values):
                raise ValueError(f"invalid optimal witness for n={n}")
            key = n, tuple(values)
            if key in seen:
                raise ValueError(f"duplicate witness for n={n}")
            seen.add(key)
            result[n].append(values)
    if not result:
        raise ValueError("empty witness corpus")
    return dict(result)


def _map(function, jobs, workers):
    if workers == 1:
        return list(map(function, jobs))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return list(pool.map(function, jobs, chunksize=1))


def _frontier_for_n(job):
    n, k, size, witnesses = job
    result = []
    for witness in witnesses:
        if len(witness) != size - 1:
            raise ValueError(f"incorrect frontier witness size at k={k}")
        for shift in range(n - k + 1):
            state = [x + shift for x in witness]
            has_add = bool(Solver(n, state).add_options())
            result.append(
                dict(
                    n=n, state=state, optimal_size=size, seed_size=len(state),
                    len=len(state), cls="frontier_open" if has_add else "frontier_jammed",
                    required_removals=0 if has_add else -1, remaining_gap=1,
                    shift=shift, source_k=k, has_add=has_add,
                )
            )
    return result


def frontier_roots(witnesses, n_min=5, n_max=120, workers=1):
    """All witnesses at the largest one-point-lower frontier, crossed with shifts."""
    jobs = []
    for n in range(n_min, n_max + 1):
        size = get_optimal_size(n)
        if size is None or size <= 1:
            raise ValueError(f"no usable exact reference for n={n}")
        k = next((k for k in range(n - 1, 0, -1)
                  if get_optimal_size(k) == size - 1), None)
        if k not in witnesses:
            raise ValueError(f"n={n} requires witnesses of frontier k={k}")
        jobs.append((n, k, size, witnesses[k]))
    return [row for rows in _map(_frontier_for_n, jobs, workers) for row in rows]


def read_exclusions(path, roots):
    """The published Parquet or a historical probe manifest; no host metadata."""
    path = Path(path)
    if path.suffix == ".parquet":
        rows = pq.read_table(path).to_pylist()
    else:
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = rows["roots"]
    result = []
    for row in rows:
        n = _integer(row["n"])
        values = sorted(_integer(x) for x in row["state"])
        if not values or not 5 <= n <= 120:
            raise ValueError("exclusions require nonempty training-domain states")
        Solver(n, values)
        index = row.get("root_index", row.get("index"))
        if index is not None:
            index = _integer(index)
            if not 0 <= index < len(roots):
                raise ValueError("exclusion root index is out of range")
            if (roots[index]["n"], roots[index]["state"]) != (n, values):
                raise ValueError("exclusion index/state differs from the regenerated roots")
        result.append(
            dict(n=n, state=values, root_index=index, cohort=row.get("cohort"))
        )
    return result


def _bits(values):
    return sum(1 << x for x in values)


def _repairs_for_n(job):
    n, candidates, witnesses, per_n, seed, max_length, horizon = job
    random.Random(seed + n).shuffle(candidates)
    size = candidates[0][1]["optimal_size"]
    pool = set()
    for values in witnesses:
        for shift in range(1 - values[0], n - values[-1] + 1):
            shifted = tuple(x + shift for x in values)
            pool.add(shifted)
            pool.add(tuple(sorted(n + 1 - x for x in shifted)))
    targets = [(target, _bits(target)) for target in sorted(pool)]
    if not targets:
        return [], {"no_witness": len(candidates)}
    result, seen, rejected = [], set(), Counter()
    for index, row in candidates:
        key = shape_key(n, row["state"])
        if key in seen:
            continue
        source = _bits(row["state"])
        target, _ = min(targets, key=lambda pair: (source ^ pair[1]).bit_count())
        # Select at the historical budget first; retiming must not alter the bank.
        original_horizon = min(max_length, _root_horizon(n, size))
        try:
            moves = build_repair(n, row["state"], target, original_horizon)
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        trajectory = dict(
            n=n, root_index=index, initial=row["state"], target=target,
            horizon=original_horizon, moves=moves,
        )
        result.append(retime_repair(trajectory, horizon))
        seen.add(key)
        if len(result) >= per_n:
            break
    return result, dict(rejected)


def expert_repairs(
    roots, witnesses, exclusions, *, per_n=16, seed=20260915,
    max_length=40, horizon=192, workers=1,
):
    excluded = {shape_key(r["n"], r["state"]) for r in exclusions}
    by_n, by_size = defaultdict(list), defaultdict(set)
    for index, row in enumerate(roots):
        if shape_key(row["n"], row["state"]) not in excluded:
            by_n[row["n"]].append((index, row))
    for rows in witnesses.values():
        for values in rows:
            by_size[len(values)].add(tuple(values))
    jobs = [
        (n, candidates, by_size[candidates[0][1]["optimal_size"]], per_n,
         seed, max_length, horizon)
        for n, candidates in sorted(by_n.items())
    ]
    result, rejected = [], Counter()
    for rows, failures in _map(_repairs_for_n, jobs, workers):
        result.extend(rows)
        rejected.update(failures)
    return result, dict(rejected)


def write_parquet(path, rows, schema=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def generate(args):
    # Preserve the original input order: root indices and seeded sampling use it.
    witnesses = read_witnesses(args.witnesses)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"format": "gemma4-ssset-offline-v1", "protocol": "budget-best-v1"}
    manifest["rules"] = {"seed": args.rule_seed}
    for split, count in (("train", args.train_rules), ("val", args.val_rules)):
        ns = tuple(n for n in range(args.n_min, args.n_max + 1)
                   if (n % 8 == 0) == (split == "val"))
        if not ns:
            raise ValueError(f"no n values for the {split} rule partition")
        seed = args.rule_seed + (10000000 if split == "val" else 0)
        rows = build_rules(count, ns, seed, args.workers)
        write_parquet(args.out / "rules" / f"{split}.parquet", rows)
        manifest["rules"][split] = {
            "rows": len(rows), "ns": ns,
            "kind_counts": dict(Counter(r["demonstrated_kind"] for r in rows)),
        }
    roots = frontier_roots(witnesses, args.n_min, args.n_max, args.workers)
    write_parquet(args.out / "roots/train.parquet", roots, ROOT_SCHEMA)
    source_ks = sorted({r["source_k"] for r in roots})
    manifest["roots"] = {
        "rows": len(roots), "n_range": [args.n_min, args.n_max],
        "classes": dict(Counter(r["cls"] for r in roots)), "source_ks": source_ks,
        "source_witnesses": sum(len(witnesses[k]) for k in source_ks),
        "rule": "largest k<n with r3(k)=r3(n)-1, all witnesses crossed with shifts 0..n-k",
    }
    print(f"ROOTS {manifest['roots']}", flush=True)
    exclusions = read_exclusions(args.exclusions, roots)
    write_parquet(args.out / "repair_exclusions.parquet", exclusions, EXCLUSION_SCHEMA)
    repairs, rejected = expert_repairs(
        roots, witnesses, exclusions, per_n=args.repairs_per_n,
        seed=args.repair_seed, max_length=args.max_repair_length,
        horizon=args.horizon, workers=args.workers,
    )
    if not repairs:
        raise ValueError("no expert repairs were generated")
    write_parquet(args.out / "repairs/train.parquet", repairs, REPAIR_SCHEMA)
    manifest["repairs"] = {
        "trajectories": len(repairs), "actions": sum(len(r["moves"]) for r in repairs),
        "seed": args.repair_seed, "per_n_cap": args.repairs_per_n,
        "max_length": args.max_repair_length, "horizon": args.horizon,
        "per_n": dict(Counter(r["n"] for r in repairs)),
        "lengths": dict(Counter(len(r["moves"]) for r in repairs)), "rejected": rejected,
        "exclusion_rows": len(exclusions),
        "excluded_symmetry_orbits": len({shape_key(r["n"], r["state"]) for r in exclusions}),
        "scope": "expert imitation only; exclusion roots remain part of the historical RL root pool",
        "retiming": "original selection and actions preserved; turns_remaining uses the configured horizon",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witnesses", type=Path, required=True,
                        help="grouped salem_spencer.parquet or legacy n/elements Parquet")
    parser.add_argument("--exclusions", type=Path, required=True,
                        help="published repair_exclusions.parquet or original probe manifest JSON")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n-min", type=int, default=5)
    parser.add_argument("--n-max", type=int, default=120)
    parser.add_argument("--train-rules", type=int, default=1536)
    parser.add_argument("--val-rules", type=int, default=192)
    parser.add_argument("--rule-seed", type=int, default=20260913)
    parser.add_argument("--repair-seed", type=int, default=20260915)
    parser.add_argument("--repairs-per-n", type=int, default=16)
    parser.add_argument("--max-repair-length", type=int, default=40)
    parser.add_argument("--horizon", type=int, default=192)
    args = parser.parse_args()
    if not 5 <= args.n_min <= args.n_max <= 120:
        parser.error("this training profile requires 5 <= n_min <= n_max <= 120")
    if min(args.workers, args.train_rules, args.val_rules, args.repairs_per_n,
           args.max_repair_length) < 1 or not args.max_repair_length <= args.horizon <= 65535:
        parser.error("invalid counts or action horizons")
    generate(args)


if __name__ == "__main__":
    main()
