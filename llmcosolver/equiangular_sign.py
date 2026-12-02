"""Sign-level EQL: exact witness demonstrations, environments and the RL curriculum."""

import argparse
import gzip
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from extremal import SignEnv, get_problem, load_witnesses
from extremal.problems.equiangular_lines.extension import clique_number, compatibility, extensions
from .episodes import angle_key
from .equiangular_rl import fixed_probe_manifest
from .equiangular_sft import digest, split_records, stop_eligible
from .supervised_sft import rows_for

ANGLES = ("1/2", "1/3", "1/5", "1/7")  # SignEnv requires rational angles
CATEGORY_WEIGHTS = {"SIGN": 5, "ADD": 2, "REMOVE": 2, "STOP": 1}


class Unavailable(Exception):
    """This witness and sample cannot supply the requested demonstration."""


def environment(row):
    env = SignEnv(get_problem("equiangular_lines", **row["parameters"]),
                  horizon=row["horizon"], max_lines=row["max_points"])
    env.reset(seed=row.get("seed"), options={"seidel": row["solution"]["seidel"],
                                             "pending": row.get("pending", ()),
                                             "best": row.get("best_solution", row["solution"])["seidel"],
                                             "initial_size": row.get("initial_size", len(row["solution"]["seidel"]))})
    env.limit_budget(row["remaining"])
    return env


def signed(matrix, rng):
    order = list(range(len(matrix)))
    rng.shuffle(order)
    signs = [rng.choice((-1, 1)) for _ in order]
    return [[matrix[a][b]*signs[i]*signs[j] for j, b in enumerate(order)] for i, a in enumerate(order)]


def prefix(matrix, count):
    return tuple(tuple(row[:count]) for row in matrix[:count])


def next_line(matrix, count):
    """The witness line after a prefix, as a sign row whose first sign is +1."""
    row = tuple(matrix[count][:count])
    return tuple(-x for x in row) if row and row[0] < 0 else row


def branch_points(rows, row):
    """Positions where both signs keep a legal completion along this row."""
    points, consistent = [], rows
    for j, value in enumerate(row):
        column = consistent[:, j]
        if column.min() != column.max():
            points.append(j)
        consistent = consistent[column == value]
    return points


def add_line(matrix, row, position=None):
    full = [list(r)+[x] for r, x in zip(matrix, row)] + [list(row)+[0]]
    order = list(range(len(matrix)))
    order.insert(len(matrix) if position is None else position, len(matrix))
    return tuple(tuple(full[a][b] for b in order) for a in order)


def jammed(problem, state, rng, max_lines=64):
    """Add uniformly random legal lines until none can be added."""
    while len(state) < max_lines:
        rows = extensions(state, problem.alpha, problem.dimension).rows
        if not len(rows):
            break
        state = add_line(state, tuple(int(x) for x in rows[rng.randrange(len(rows))]))
    return state


def wrong_line(problem, matrix, rng, max_state_lines, seconds):
    """A full-rank witness prefix plus one legal line after which adding lines alone
    can no longer reach the source size (exact clique number), and its index."""
    d, n = problem.dimension, len(matrix)
    if min(n, max_state_lines)-1 < d:
        raise Unavailable
    count = rng.randint(d, min(n, max_state_lines)-1)
    state = prefix(matrix, count)
    ext = extensions(state, problem.alpha, d)
    if ext.rank < d:
        raise Unavailable
    compatible = compatibility(state, problem.alpha, d)
    need, deadline = n-count-1, time.monotonic()+seconds
    for v in rng.sample(range(len(ext.rows)), len(ext.rows)):
        neighbours = np.flatnonzero(compatible[v])
        try:
            omega = len(neighbours) if len(neighbours) < need else clique_number(
                compatible[np.ix_(neighbours, neighbours)], deadline)
        except TimeoutError:
            raise Unavailable from None
        if omega < need:
            position = rng.randrange(count+1)
            return add_line(state, tuple(int(x) for x in ext.rows[v]), position), position
    raise Unavailable


def action_row(record, category, rng, *, horizon=192, max_points=64, max_state_lines=48, clique_seconds=2.0):
    alpha, d = record["solution"]["alpha"], record["parameters"]["dimension"]
    problem = get_problem("equiangular_lines", dimension=d, alpha=alpha)
    matrix = signed(record["solution"]["seidel"], rng)
    n, pending = len(matrix), ()
    if category == "ADD":
        state, action = prefix(matrix, rng.randrange(min(n, max_state_lines+1))), {"action": "ADD"}
    elif category == "SIGN":
        count = rng.randrange(1, min(n, max_state_lines+1))
        state, row = prefix(matrix, count), next_line(matrix, count)
        points = branch_points(extensions(state, problem.alpha, d).rows, row)
        if not points:
            raise Unavailable
        j = rng.choice(points)
        pending, action = row[:j], {"action": "PLUS" if row[j] > 0 else "MINUS"}
    elif category == "REMOVE":
        state, index = wrong_line(problem, matrix, rng, max_state_lines, clique_seconds)
        action = {"action": "REMOVE", "id": index}
    elif category == "STOP":
        if not stop_eligible(record, max_state_lines):
            raise Unavailable
        state, action = prefix(matrix, n), {"action": "STOP"}
    else:
        raise ValueError("unknown demonstration category")
    minimum_turns = 1 if category == "STOP" else n-len(state)+(2 if category == "REMOVE" else 0)
    if minimum_turns > horizon:
        raise Unavailable
    row = {"schema": "equiangular.sign-sft.v1", "problem": "equiangular_lines",
           "parameters": {"dimension": d, "alpha": alpha},
           "solution": {"seidel": [list(r) for r in state], "alpha": alpha}, "pending": list(pending),
           "remaining": rng.randint(minimum_turns, horizon), "horizon": horizon, "max_points": max_points,
           "category": category, "kind": action["action"], "action": action,
           "source_geometry": record["geometry_class"], "source_size": n,
           "source_status": record["global_status"], "on_policy": False}
    env = environment(row)
    parsed = env.parse_action(json.dumps(action))
    if parsed is None or not env.is_legal(parsed):
        raise AssertionError("witness-derived action failed exact replay")
    row["messages"] = [*env.messages(), {"role": "assistant", "content": json.dumps(action, separators=(",", ":"))}]
    row["prompt_id"] = digest(row["messages"][:-1])
    row["example_id"] = digest(row["messages"])
    return row


def generate_split(records, per_dimension, seed, *, forbidden_prompts=(), max_state_lines=48):
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        groups[row["parameters"]["dimension"]][str(angle_key(row["solution"]["alpha"]))].append(row)
    rng, seen, result = random.Random(seed), set(), []
    for dimension, angles in sorted(groups.items()):
        weights, made, failed = dict(CATEGORY_WEIGHTS), Counter(), Counter()
        for _ in range(100*per_dimension):
            if sum(made.values()) == per_dimension or not weights:
                break
            category = rng.choices(list(weights), weights=list(weights.values()))[0]
            record = rng.choice(angles[rng.choice(sorted(angles))])
            try:
                row = action_row(record, category, rng, max_state_lines=max_state_lines)
            except Unavailable:
                row = None
            if row is None or row["example_id"] in seen or row["prompt_id"] in forbidden_prompts:
                failed[category] += 1
                # Drop a category this dimension (almost) never supplies.
                if failed[category] >= 50 and failed[category] > 20*(made[category]+1):
                    weights.pop(category)
                continue
            seen.add(row["example_id"])
            result.append(row)
            made[category] += 1
        if sum(made.values()) < per_dimension:
            raise RuntimeError(f"cannot obtain enough distinct examples at dimension {dimension}")
    rng.shuffle(result)
    return result


def witness_records(path, dimensions, angles):
    return [r for r in load_witnesses("equiangular_lines", path, verify=True, dimension_range=tuple(dimensions))
            if dimensions[0] <= r["parameters"]["dimension"] <= dimensions[1]
            and any(angle_key(r["solution"]["alpha"]) == angle_key(a) for a in angles)]


def generate(args):
    out = Path(args.out)
    if out.exists():
        raise ValueError("choose a new SFT dataset directory")
    records = witness_records(args.witnesses, (args.train_min, args.eval_max), ANGLES)
    partitions = split_records(records, [args.train_min, args.train_max], [args.train_max+1, args.eval_max], args.seed)
    out.mkdir(parents=True)
    manifest = dict(format="equiangular.sign-sft.v1", source=str(Path(args.witnesses).resolve()),
                    source_sha256=hashlib.sha256(Path(args.witnesses).read_bytes()).hexdigest(),
                    train_dimensions=[args.train_min, args.train_max], eval_dimensions=[args.train_max+1, args.eval_max],
                    angle_grid=ANGLES, seed=args.seed, horizon=192, max_points=64, max_state_lines=48,
                    grammar="exact_sign_v1", prompt_version="sign_lower_triangle_v1",
                    split_policy="canonical full-witness geometry disjoint; identical validation prompts excluded",
                    sampling="per dimension: category weights SIGN 5, ADD 2, REMOVE 2, STOP 1; uniform angle then witness",
                    sign_policy="witness next line, one uniformly chosen branch position; forced signs never supervised",
                    remove_policy="full-rank witness prefix plus a legal line whose add-only completion provably "
                                  "misses the source size (exact clique number); REMOVE that line",
                    stop_policy="only at an attained rigorous fixed-angle/global upper bound", splits={})
    forbidden = set()
    for index, (split, count) in enumerate((("train", args.train_per_dimension), ("validation", args.val_per_dimension),
                                            ("ood", args.ood_per_dimension))):
        rows = generate_split(partitions[split], count, args.seed+index*100003,
                              forbidden_prompts=forbidden if split != "train" else ())
        path = out / f"{split}.jsonl.gz"
        with gzip.open(path, "wt") as handle:
            for row in rows:
                row["split"] = split
                handle.write(json.dumps(row, separators=(",", ":"))+"\n")
        forbidden.update(row["prompt_id"] for row in rows)
        manifest["splits"][split] = dict(rows=len(rows), kinds=dict(Counter(r["kind"] for r in rows)),
            categories=dict(Counter(r["category"] for r in rows)),
            dimensions=dict(Counter(r["parameters"]["dimension"] for r in rows)),
            source_geometries=len({r["geometry_class"] for r in partitions[split]}),
            source_rows=len(partitions[split]), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(json.dumps({"split": split, **manifest["splits"][split]}), flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


class Curriculum:
    def __init__(self, cfg):
        self.cfg = cfg
        manifest_path = Path(cfg["data"]) / "manifest.json"
        self.manifest = manifest = json.loads(manifest_path.read_text())
        source_hash = hashlib.sha256(Path(cfg["witnesses"]).read_bytes()).hexdigest()
        if source_hash != manifest["source_sha256"]:
            raise ValueError("RL witnesses differ from the frozen SFT source")
        records = witness_records(cfg["witnesses"], (manifest["train_dimensions"][0], manifest["eval_dimensions"][1]),
                                  manifest["angle_grid"])
        partitions = split_records(records, manifest["train_dimensions"], manifest["eval_dimensions"], manifest["seed"])
        self.geometry_ids = {split: {r["geometry_class"] for r in rows} for split, rows in partitions.items()}
        if self.geometry_ids["train"] & (self.geometry_ids["validation"] | self.geometry_ids["ood"]):
            raise ValueError("held-out full geometry appears in RL training")
        self.groups = defaultdict(list)
        for row in partitions["train"]:
            self.groups[(row["parameters"]["dimension"], row["solution"]["alpha"])].append(row)
        self.keys = sorted(self.groups)
        self.weights = [cfg["angle_weights"].get(alpha, 1.0)*dimension**cfg["dimension_power"]
                        for dimension, alpha in self.keys]
        self.rows = {split: rows_for(cfg["data"], split) for split in ("train", "validation", "ood")}
        if any(row["source_geometry"] not in self.geometry_ids[split] for split, rows in self.rows.items() for row in rows):
            raise ValueError("action data do not match the frozen full-witness split")
        self.experts = defaultdict(lambda: defaultdict(list))
        for row in self.rows["train"]:
            self.experts[row["parameters"]["dimension"]][row["kind"]].append(row)
        self.identity = dict(source_sha256=source_hash,
            dataset_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            split_seed=manifest["seed"], train_dimensions=manifest["train_dimensions"],
            eval_dimensions=manifest["eval_dimensions"], angle_grid=manifest["angle_grid"],
            train_geometry_ids_sha256=hashlib.sha256(json.dumps(sorted(self.geometry_ids["train"])).encode()).hexdigest(),
            geometries={s: len(ids) for s, ids in self.geometry_ids.items()},
            root_mixture=cfg["root_mixture"], angle_weights=cfg["angle_weights"], dimension_power=cfg["dimension_power"],
            expert_kind_weights=cfg["expert_kind_weights"],
            root_sampling="(dimension, angle) weighted by angle weight times dimension**power, then training witness; "
                          "signed permutations; repair roots are random legal completions jammed below the source size",
            max_points=manifest["max_points"], grammar=manifest["grammar"], prompt_version=manifest["prompt_version"])

    def sample(self, seed):
        rng = random.Random(seed)
        environments, metadata = [], []
        for _ in range(self.cfg["roots_per_rank"]):
            dimension, alpha = rng.choices(self.keys, weights=self.weights)[0]
            record = rng.choice(self.groups[(dimension, alpha)])
            problem = get_problem("equiangular_lines", dimension=dimension, alpha=alpha)
            matrix = signed(record["solution"]["seidel"], rng)
            n = len(matrix)
            modes = self.cfg["root_mixture"]
            mode = rng.choices(list(modes), weights=list(modes.values()))[0]
            early = prefix(matrix, rng.randint(1, max(1, min(n-1, dimension//2))))
            if mode == "empty":
                state = ()
            elif mode == "early":
                state = early
            elif mode == "uniform_prefix":
                state = prefix(matrix, rng.randrange(n))
            elif mode == "near_witness":
                state = prefix(matrix, max(0, n-rng.randint(1, min(n, 4))))
            elif mode == "repair":
                state = jammed(problem, early, rng, self.manifest["max_points"])
                if len(state) >= n:
                    mode, state = "early", early  # this random completion was not a trap
            else:
                raise ValueError(f"unknown root mode: {mode}")
            env = SignEnv(problem, horizon=self.cfg["search"]["horizon"], max_lines=self.manifest["max_points"])
            env.reset(seed=seed, options={"seidel": state})
            environments.append(env)
            metadata.append(dict(dimension=dimension, alpha=alpha, initial_size=len(state), source_size=n,
                                 source_geometry=record["geometry_class"], root_mode=mode))
        experts = []
        for _ in range(self.cfg["expert_actions_per_rank"]):
            kinds = self.experts[rng.choice(sorted(self.experts))]
            weights = self.cfg["expert_kind_weights"]
            available = [k for k in sorted(kinds) if weights.get(k, 0) > 0]
            kind = rng.choices(available, weights=[weights[k] for k in available])[0]
            experts.append(rng.choice(kinds[kind]))
        return environments, experts, metadata

    def fixed_probes(self, options):
        return fixed_probe_manifest(self.rows, self.cfg, options, self.identity, self.geometry_ids["train"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data")
    data.add_argument("--witnesses", type=Path, required=True)
    data.add_argument("--out", type=Path, required=True)
    data.add_argument("--train-min", type=int, default=2)
    data.add_argument("--train-max", type=int, default=14)
    data.add_argument("--eval-max", type=int, default=18)
    data.add_argument("--train-per-dimension", type=int, default=1024)
    data.add_argument("--val-per-dimension", type=int, default=96)
    data.add_argument("--ood-per-dimension", type=int, default=64)
    data.add_argument("--seed", type=int, default=20261020)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
