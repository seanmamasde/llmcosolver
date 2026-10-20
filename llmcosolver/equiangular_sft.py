"""Exact witness-derived EQL action data and its supervised warmup entry point."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from extremal import GramEnv, get_problem, load_witnesses
from .episodes import angle_key

ANGLES = ("1/2", {"inverse_sqrt": 5}, "1/3", "1/5", "1/7")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def environment(row):
    env = GramEnv(get_problem("equiangular_lines", **row["parameters"]),
                  horizon=row["horizon"], max_points=row["max_points"])
    env.reset(seed=row.get("seed"), options={"solution": row["solution"]})
    env.limit_budget(row["remaining"])
    return env


def stop_eligible(record, max_state_lines):
    n = record["objective"]
    problem = get_problem("equiangular_lines", dimension=record["parameters"]["dimension"],
                          alpha=record["solution"]["alpha"])
    return n <= max_state_lines and n == problem.reference.upper


def action_row(record, kind, rng, *, horizon=192, max_points=64, max_state_lines=48):
    matrix = record["solution"]["seidel"]
    n, d = len(matrix), record["parameters"]["dimension"]
    order = list(range(n))
    rng.shuffle(order)
    signs = [rng.choice((-1, 1)) for _ in order]
    transformed = [[matrix[a][b]*signs[i]*signs[j] for j, b in enumerate(order)] for i, a in enumerate(order)]
    if kind == "ADD":
        count = rng.randrange(min(n, max_state_lines+1))
        action = {"action": "ADD", "row": transformed[count][:count]}
    elif kind == "REMOVE":
        count = rng.randint(1, min(max(1, n-1), max_state_lines))
        action = {"action": "REMOVE", "id": rng.randrange(count)}
    elif kind == "STOP":
        if not stop_eligible(record, max_state_lines):
            raise ValueError("STOP supervision requires attaining a rigorous fixed-angle/global upper bound")
        count, action = n, {"action": "STOP"}
    else:
        raise ValueError("unknown action kind")
    row = {"schema": "equiangular.action-sft.v1", "problem": "equiangular_lines",
           "parameters": {"dimension": d, "alpha": record["solution"]["alpha"]},
           "solution": {"seidel": [r[:count] for r in transformed[:count]], "alpha": record["solution"]["alpha"]},
           "remaining": rng.randint(1, horizon), "horizon": horizon, "max_points": max_points,
           "kind": kind, "action": action, "source_geometry": record["geometry_class"],
           "source_size": n, "source_status": record["global_status"], "on_policy": False}
    env = environment(row)
    parsed = env.parse_action(action)
    if parsed is None or not env.is_legal(parsed):
        raise AssertionError("witness-derived action failed exact replay")
    row["messages"] = [*env.messages(), {"role": "assistant", "content": json.dumps(action, separators=(",", ":"))}]
    row["prompt_id"] = digest(row["messages"][:-1])
    row["example_id"] = digest(row["messages"])
    return row


def split_records(records, train_range, eval_range, seed):
    low = [r for r in records if train_range[0] <= r["parameters"]["dimension"] <= train_range[1]]
    scopes = defaultdict(set)
    for row in low:
        scopes[(row["parameters"]["dimension"], str(angle_key(row["solution"]["alpha"])))].add(row["geometry_class"])
    protected = set().union(*(ids for ids in scopes.values() if len(ids) < 10))
    candidates = sorted({r["geometry_class"] for r in low}-protected)
    random.Random(seed).shuffle(candidates)
    validation_ids = set(candidates[:max(1, len(candidates)//10)])
    train = [r for r in low if r["geometry_class"] not in validation_ids]
    validation = [r for r in low if r["geometry_class"] in validation_ids]
    used = {r["geometry_class"] for r in low}
    ood = [r for r in records if eval_range[0] <= r["parameters"]["dimension"] <= eval_range[1]
           and r["geometry_class"] not in used]
    if not train or not validation or not ood:
        raise ValueError("need nonempty geometry-disjoint train/validation/OOD splits")
    return dict(train=train, validation=validation, ood=ood)


def generate_split(records, per_dimension, seed, *, forbidden_prompts=(), max_state_lines=48):
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        groups[row["parameters"]["dimension"]][str(angle_key(row["solution"]["alpha"]))].append(row)
    rng, seen, result = random.Random(seed), set(), []
    for dimension, angles in sorted(groups.items()):
        eligible = {kind: {a: [r for r in rows if kind != "STOP" or stop_eligible(r, max_state_lines)]
                           for a, rows in angles.items()} for kind in ("ADD", "REMOVE", "STOP")}
        eligible = {kind: {a: rows for a, rows in buckets.items() if rows} for kind, buckets in eligible.items()}
        kinds = [kind for kind, buckets in eligible.items() if buckets]
        for i in range(per_dimension):
            kind = kinds[i % len(kinds)]
            buckets = eligible[kind]
            for _ in range(20000):
                record = rng.choice(buckets[rng.choice(sorted(buckets))])
                row = action_row(record, kind, rng, max_state_lines=max_state_lines)
                if row["example_id"] not in seen and row["prompt_id"] not in forbidden_prompts:
                    seen.add(row["example_id"])
                    result.append(row)
                    break
            else:
                raise RuntimeError(f"cannot obtain enough distinct {kind} examples at dimension {dimension}")
    rng.shuffle(result)
    return result


def generate(args):
    out = Path(args.out)
    if out.exists():
        raise ValueError("choose a new SFT dataset directory")
    records = [r for r in load_witnesses("equiangular_lines", args.witnesses, verify=True,
                                        dimension_range=(args.train_min, args.eval_max))
               if args.train_min <= r["parameters"]["dimension"] <= args.eval_max
               and any(angle_key(r["solution"]["alpha"]) == angle_key(a) for a in ANGLES)]
    partitions = split_records(records, [args.train_min, args.train_max], [args.train_max+1, args.eval_max], args.seed)
    out.mkdir(parents=True)
    manifest = dict(format="equiangular.action-sft.v1", source=str(Path(args.witnesses).resolve()),
                    source_sha256=hashlib.sha256(Path(args.witnesses).read_bytes()).hexdigest(),
                    train_dimensions=[args.train_min, args.train_max], eval_dimensions=[args.train_max+1, args.eval_max],
                    angle_grid=ANGLES, seed=args.seed, horizon=192, max_points=64, max_state_lines=48,
                    grammar="full_seidel_row_v1", prompt_version="explicit_exact_gram_constraints_v1",
                    split_policy="canonical full-witness geometry disjoint; identical validation prompts excluded",
                    sampling="balanced dimension and available action kind; uniform angle then witness",
                    stop_policy="only at an attained rigorous fixed-angle/global upper bound", splits={})
    forbidden = set()
    for index, (split, examples) in enumerate((('train', args.train_per_dimension), ('validation', args.val_per_dimension), ('ood', args.ood_per_dimension))):
        rows = generate_split(partitions[split], examples, args.seed+index*100003,
                              forbidden_prompts=forbidden if split != "train" else ())
        path = out / f"{split}.jsonl.gz"
        with gzip.open(path, "wt") as handle:
            for row in rows:
                row["split"] = split
                handle.write(json.dumps(row, separators=(",", ":"))+"\n")
        forbidden.update(row["prompt_id"] for row in rows)
        manifest["splits"][split] = dict(rows=len(rows), kinds=dict(Counter(r["kind"] for r in rows)),
            dimensions=dict(Counter(r["parameters"]["dimension"] for r in rows)),
            source_geometries=len({r["geometry_class"] for r in partitions[split]}),
            source_rows=len(partitions[split]), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(json.dumps({"split": split, **manifest["splits"][split]}), flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


def load_rows(directory, split):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / f"{split}.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError("SFT dataset checksum differs")
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data")
    data.add_argument("--witnesses", type=Path, required=True)
    data.add_argument("--out", type=Path, required=True)
    data.add_argument("--train-min", type=int, default=2)
    data.add_argument("--train-max", type=int, default=14)
    data.add_argument("--eval-max", type=int, default=18)
    data.add_argument("--train-per-dimension", type=int, default=512)
    data.add_argument("--val-per-dimension", type=int, default=96)
    data.add_argument("--ood-per-dimension", type=int, default=64)
    data.add_argument("--seed", type=int, default=20261012)
    args = parser.parse_args()
    generate(args)


if __name__ == "__main__":
    main()
