"""Exactly validated, size-monotone collections of evaluation witnesses."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from extremal.problems.salem_spencer.reference import reference
from extremal.problems.salem_spencer.verifier import is_valid


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def checked(n, values):
    if not values or any(type(x) is not int for x in values):
        raise ValueError(f"nonempty integer witness required at n={n}")
    result = tuple(sorted(values))
    if len(set(result)) != len(result) or not is_valid(result, n):
        raise ValueError(f"invalid evaluation witness at n={n}")
    upper = reference(n).upper
    if upper is not None and len(result) > upper:
        raise ValueError(f"witness exceeds the reference upper bound at n={n}")
    return result


def merge_best(n, old, incoming):
    values = {checked(n, s) for s in old}
    values.update(checked(n, s) for s in incoming)
    size = max(map(len, values), default=0)
    return sorted(s for s in values if len(s) == size)


def load_bank(path):
    raw = json.loads(Path(path).read_text())
    return {int(n): merge_best(int(n), (), rows) for n, rows in raw.items()}


def collect_runs(paths, lo=116, hi=211):
    bank, seen, sources = {}, set(), []
    for root in map(Path, paths):
        manifest = json.loads((root / "manifest.json").read_text())
        source = dict(name=root.name, checkpoint=manifest["checkpoint"],
                      nominal_seconds=manifest.get("seconds_per_n"))
        files = [root / "global_best_sets.json"]
        files += [p for folder in ("shared", "partial", "bridges", "bridge_baselines")
                  for p in sorted((root / folder).glob("n_*.json"))]
        source["record_kinds"] = sorted({p.parent.name for p in files[1:]})
        for path in files:
            data = json.loads(path.read_text())
            groups = data.items() if path.name == "global_best_sets.json" else (
                (int(path.stem[2:]), data["sets"]),
            )
            for key, rows in groups:
                n = int(key)
                if not lo <= n <= hi:
                    continue
                old = bank.setdefault(n, set())
                for values in rows:
                    if not values or any(type(x) is not int for x in values):
                        raise ValueError(f"nonempty integer witness required at n={n}")
                    # Check each unique (n,set) once, including lower-sized inputs.
                    identity = (n, tuple(sorted(values)))
                    if identity not in seen:
                        checked(n, values)
                        seen.add(identity)
                    old.add(identity[1])
        sources.append(source)
    result = {}
    for n, rows in bank.items():
        size = max(map(len, rows))
        result[n] = sorted(s for s in rows if len(s) == size)
    if set(result) != set(range(lo, hi + 1)):
        raise ValueError("prior evaluations do not cover the requested interval")
    return result, sources


def summary(bank):
    return [dict(n=n, best_size=len(rows[0]), known_optimal_size=reference(n).optimal,
                 optimal_reached=len(rows[0]) == reference(n).optimal,
                 solution_count=len(rows)) for n, rows in sorted(bank.items())]


def unmet(bank):
    return [row["n"] for row in summary(bank) if not row["optimal_reached"]]


def merge_stage(bank, n, rows, propagate=True):
    old_size, old_count = len(bank[n][0]), len(bank[n])
    bank[n] = merge_best(n, bank[n], rows)
    changes = [dict(n=n, kind="evaluated", previous_size=old_size,
                    best_size=len(bank[n][0]), previous_count=old_count,
                    solution_count=len(bank[n]))]
    if propagate and len(bank[n][0]) == reference(n).optimal:
        for target in sorted(k for k in bank if k > n):
            if reference(target).optimal != len(bank[n][0]):
                break
            before = bank[target]
            bank[target] = merge_best(target, before, bank[n])
            if bank[target] != before:
                changes.append(dict(n=target, kind="verified_embedding", source_n=n,
                                    previous_size=len(before[0]), best_size=len(bank[target][0]),
                                    solution_count=len(bank[target])))
    return changes


def export(bank, directory, metadata):
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "best_sets.json", {str(n): rows for n, rows in sorted(bank.items())})
    rows = [{**row, "sets": bank[row["n"]]} for row in summary(bank)]
    temporary = directory / "best_sets.parquet.tmp"
    pq.write_table(pa.Table.from_pylist(rows), temporary, compression="zstd")
    temporary.replace(directory / "best_sets.parquet")
    payload = dict(format="ssset-evaluation-best-v1", updated_utc=datetime.now(timezone.utc).isoformat(),
                   merge_rule="union equal-size maxima; replace only on larger size",
                   enumeration_complete=False, instances=summary(bank), unmet=unmet(bank), **metadata)
    atomic_json(directory / "summary.json", payload)


def publish(directory, repo_id, message, path_in_repo="eval_results"):
    from huggingface_hub import HfApi, get_token

    if not get_token():
        raise RuntimeError("HF authentication pending")
    review = repo_id == "rl-bandit-lab/gemma4_ssset"
    return HfApi().upload_folder(repo_id=repo_id, repo_type="model", revision="main", create_pr=review,
                                folder_path=str(directory), path_in_repo=path_in_repo,
                                commit_message=message, ignore_patterns=["*.tmp", "*.lock"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge = commands.add_parser("collect")
    merge.add_argument("--runs", type=Path, nargs="+", required=True)
    merge.add_argument("--out", type=Path, required=True)
    upload = commands.add_parser("publish")
    upload.add_argument("--out", type=Path, required=True)
    upload.add_argument("--repo", default="rl-bandit-lab/gemma4_ssset")
    upload.add_argument("--message", default="Update validated SSSet evaluation results")
    upload.add_argument("--path-in-repo", default="eval_results")
    args = parser.parse_args()
    if args.command == "collect":
        if args.out.exists():
            raise ValueError("choose a new archive directory")
        bank, sources = collect_runs(args.runs)
        export(bank, args.out, dict(sources=sources, generation=0, stage_updates=[]))
        atomic_json(args.out / "baseline_summary.json", dict(instances=summary(bank), unmet=unmet(bank)))
        print(json.dumps(dict(unmet=unmet(bank), best_sets=sum(map(len, bank.values())))))
    else:
        print(publish(args.out, args.repo, args.message, args.path_in_repo))


if __name__ == "__main__":
    main()
