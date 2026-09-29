"""Bounded CPU pilot collection; use --require-jammed for hard repair examples."""

import argparse
import gzip
import hashlib
import json
import random
import shutil
import time
from collections import Counter
from pathlib import Path

from llmcosolver.data import repair_record, replay
from llmcosolver.pools import geometric_pool, greedy_selection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--problem", choices=["kissing_number", "equiangular_lines"], required=True
    )
    p.add_argument("--dimensions", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--instances", type=int, default=16)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--horizon", type=int, default=192)
    p.add_argument("--max-seconds", type=float, default=3600)
    p.add_argument("--max-mib", type=float, default=128)
    p.add_argument("--min-free-gib", type=float, default=2)
    p.add_argument("--require-jammed", action="store_true")
    a = p.parse_args()
    if min(a.instances, a.episodes, a.horizon, a.max_seconds, a.max_mib) <= 0:
        p.error("budgets must be positive")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "pools").mkdir()
    (a.out / "shards").mkdir()
    families = {
        "kissing/D_roots": "train",
        "kissing/E_roots": "validation",
        "equiangular/simplex": "test",
        "equiangular/alpha_1_3": "train",
        "equiangular/witt": "validation",
    }
    manifest = {
        "schema": "extremal.dataset.v1",
        "problem": a.problem,
        "dimensions": a.dimensions,
        "seed": a.seed,
        "split_families": families,
        "scope": "finite_pool",
        "generator_version": "llmcosolver0.1.0",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "note": "Known construction teachers and exact rational rotations; no global optimality inferred from heuristic search",
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    start = time.monotonic()
    count = 0
    stats = Counter()
    seen = set()
    reason = "requested_instances_complete"
    for index in range(a.instances):
        if time.monotonic() - start > a.max_seconds:
            reason = "time_budget"
            break
        pool, targets, split = geometric_pool(
            a.problem,
            a.dimensions[index % len(a.dimensions)],
            seed=a.seed + 100003 * index,
        )
        with gzip.open(a.out / "pools" / f"{pool.identifier}.json.gz", "wt") as f:
            json.dump(pool.to_spec(), f)
        temporary = a.out / "shards" / f"{index:05d}.partial"
        final = temporary.with_suffix(".jsonl.gz")
        with gzip.open(temporary, "wt") as f:
            for sample in range(a.episodes):
                if time.monotonic() - start > a.max_seconds:
                    reason = "time_budget"
                    break
                if shutil.disk_usage(a.out).free < a.min_free_gib * 1024**3:
                    reason = "low_disk"
                    break
                rng = random.Random(a.seed + 100003 * index + 997 * sample)
                row = None
                for attempt in range(64 if a.require_jammed else 1):
                    if time.monotonic() - start > a.max_seconds:
                        reason = "time_budget"
                        break
                    initial = greedy_selection(pool, rng)
                    improving = [t for t in targets if len(t) > len(initial)]
                    jammed = True
                    if not improving:
                        if a.require_jammed:
                            continue
                        initial = tuple(
                            sorted(
                                rng.sample(
                                    initial,
                                    max(
                                        0,
                                        len(initial)
                                        - rng.randint(1, min(5, len(initial))),
                                    ),
                                )
                            )
                        )
                        improving = [t for t in targets if len(t) > len(initial)]
                        jammed = False
                    target = min(improving, key=lambda t: len(set(t) ^ set(initial)))
                    if len(set(target) ^ set(initial)) > a.horizon:
                        continue
                    row = repair_record(
                        pool, initial, target, horizon=a.horizon, split=split
                    )
                    row.update(
                        initial_jammed=jammed,
                        removes=len(set(initial) - set(target)),
                        sample_seed=a.seed + 100003 * index + 997 * sample,
                    )
                    break
                if row is None:
                    stats["unusable_attempts"] += 1
                    continue
                key = (pool.identifier, tuple(row["initial"]), tuple(row["target"]))
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)
                list(replay(pool, row))
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
                f.flush()
                count += 1
                stats[split] += 1
                stats["actions"] += len(row["moves"])
                stats["jammed"] += int(row["initial_jammed"])
                total = sum(x.stat().st_size for x in a.out.rglob("*") if x.is_file())
                if total > a.max_mib * 1024**2:
                    reason = "output_budget"
                    break
        temporary.replace(final)
        (a.out / "status.json").write_text(
            json.dumps(
                {"status": "running", "records": count, "counts": dict(stats)}, indent=2
            )
        )
        if reason != "requested_instances_complete":
            break
    result = {
        "status": "completed",
        "reason": reason,
        "records": count,
        "counts": dict(stats),
        "seconds": time.monotonic() - start,
    }
    (a.out / "status.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
