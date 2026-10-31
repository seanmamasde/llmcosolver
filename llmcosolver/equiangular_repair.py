"""Exact multi-action EQL repair teachers and a witness-balanced curriculum."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

from extremal import SignEnv, get_problem, load_witnesses
from extremal.problems.equiangular_lines.extension import extensions, greedy_sizes
from extremal.sign_env import ADD, MINUS, PLUS, STOP
from .episodes import angle_key
from .equiangular_sign import Unavailable, add_line, environment, prefix, signed
from .equiangular_sft import ANGLES, digest, split_records
from .supervised_sft import rows_for
from .equiangular_rl import fixed_probe_manifest


def trajectory(record, rng, *, repair=True, horizon=192, max_points=64, retained_count=None, env_factory=SignEnv):
    """Retain a witness prefix, jam it with other lines, then remove and rebuild.

    Every teacher suffix fits its displayed budget and the final witness strictly
    improves the root. No claim that this is the shortest repair to any optimum.
    """
    d, spec = record["parameters"]["dimension"], record["solution"]["alpha"]
    problem = get_problem("equiangular_lines", dimension=d, alpha=spec)
    if not problem.verify(record["solution"]):
        raise ValueError("infeasible source witness")
    target = signed(record["solution"]["seidel"], rng)
    n = len(target)
    if n < 2 or n > max_points:
        raise Unavailable
    if retained_count is not None and (type(retained_count) is not int or not 0 <= retained_count < n):
        raise ValueError("retained count must be an integer below the witness size")
    count = (rng.randrange(1, max(2, n-2)) if repair else rng.randrange(n)) if retained_count is None else retained_count
    retained = prefix(target, count)
    matrix = retained
    if repair:
        while len(matrix) < n:
            rows = extensions(matrix, problem.alpha, d).rows
            if not len(rows):
                break
            missing = {tuple(target[i][:count]) for i in range(count, n)}
            missing |= {tuple(-x for x in row) for row in missing}
            choices = [tuple(map(int, row)) for row in rows if tuple(row[:count]) not in missing]
            if not choices:
                raise Unavailable
            matrix = add_line(matrix, rng.choice(choices))
        extras = len(matrix)-count
        if extras < 1 or len(matrix) >= n or len(extensions(matrix, problem.alpha, d).rows):
            raise Unavailable
    else:
        extras = 0
    turns = extras+n-count
    if turns > horizon:
        raise Unavailable
    # Shuffle distractors among retained lines; removal IDs cannot reveal the answer.
    order = list(range(len(matrix)))
    rng.shuffle(order)
    initial = tuple(tuple(matrix[a][b] for b in order) for a in order)
    keep = [i for i in order if i < count]
    target_order = keep + list(range(count, n))
    target = [[target[a][b] for b in target_order] for a in target_order]
    for i in range(count, n):
        if i and target[i][0] < 0:
            for j in range(n):
                target[i][j] *= -1
                target[j][i] *= -1
    env = env_factory(problem, horizon=horizon, max_lines=max_points)
    env.reset(options={"seidel": initial})
    env.limit_budget(rng.randint(turns, horizon))
    ident = digest([problem.parameters(), record["geometry_class"], initial, target, env.state.remaining])
    actions = []

    def apply(action):
        row = dict(schema="equiangular.repair-sft.v2", problem="equiangular_lines",
                   parameters=problem.parameters(),
                   solution={"seidel": [list(r) for r in env.state.matrix], "alpha": spec},
                   best_solution=env.best_solution(), initial_size=env.state.initial_size,
                   pending=list(env.state.pending), remaining=env.state.remaining,
                   horizon=horizon, max_points=max_points, action=env.action_dict(action),
                   kind=env.action_dict(action)["action"], source_geometry=record["geometry_class"],
                   source_size=n, source_status=record["global_status"], on_policy=False,
                   trajectory_id=ident, trajectory_step=len(actions), repair_removals=extras)
        row["messages"] = [*env.messages(), {"role": "assistant", "content": json.dumps(row["action"], separators=(",", ":"))}]
        row["prompt_id"], row["example_id"] = digest(row["messages"][:-1]), digest(row["messages"])
        if not env.is_legal(action) or env.step(action)[-1]["invalid_action"]:
            raise AssertionError("teacher failed exact replay")
        actions.append(row)

    for i in reversed(range(len(order))):
        if order[i] >= count:
            apply(4+i)
    while len(env.state.matrix) < n:
        i = len(env.state.matrix)
        apply(ADD)
        while env.state.pending:
            apply(PLUS if target[i][len(env.state.pending)] == 1 else MINUS)
    assert env.problem.verify(env.best_solution()) and env.info()["best_objective"] > len(initial)
    assert env.state.matrix == tuple(map(tuple, target))
    if env.state.remaining and env.is_legal(STOP) and n == problem.reference.upper:
        apply(STOP)
    return actions


def generate(args):
    if min(args.train_trajectories, args.eval_trajectories) < 1:
        raise ValueError("positive trajectory counts required")
    if args.out.exists():
        raise ValueError("choose a new dataset directory")
    records = list(load_witnesses("equiangular_lines", args.witnesses, verify=True,
                                 dimension_range=(2, 18)))
    records = [r for r in records if any(angle_key(r["solution"]["alpha"]) == angle_key(a) for a in ANGLES)]
    partitions = split_records(records, [2, 14], [15, 18], args.seed)
    args.out.mkdir(parents=True)
    manifest = dict(format="equiangular.repair-sft.v2", source=str(args.witnesses.resolve()),
        source_sha256=hashlib.sha256(args.witnesses.read_bytes()).hexdigest(), seed=args.seed,
        train_dimensions=[2, 14], eval_dimensions=[15, 18], angle_grid=ANGLES,
        horizon=192, max_points=64, grammar="exact_sign_v2", prompt_version="sign_lower_triangle_v1",
        expert_policy="complete exact construction or jammed multi-removal repair; every suffix fits its budget",
        state_contract="current, pending, best witness, initial size and remaining budget",
        witness_sampling="uniform angle within dimension, then source witness",
        split_policy="full source geometry disjoint; held-out prompts exclude train; lineage may overlap", splits={})
    forbidden = set()
    for split, wanted in (("train", args.train_trajectories), ("validation", args.eval_trajectories),
                           ("ood", args.eval_trajectories)):
        groups = defaultdict(list)
        for row in partitions[split]:
            groups[row["parameters"]["dimension"]].append(row)
        rng = random.Random(args.seed+{"train": 0, "validation": 100003, "ood": 200006}[split])
        actions, trajectories, seen = [], [], set()
        for d, values in sorted(groups.items()):
            angles = defaultdict(list)
            for record in values:
                angles[str(angle_key(record["solution"]["alpha"]))].append(record)
            made = 0
            for attempt in range(wanted*100):
                if made >= wanted:
                    break
                record = rng.choice(angles[rng.choice(sorted(angles))])
                repair = attempt % 4 != 0
                try:
                    rows = trajectory(record, rng, repair=repair)
                except Unavailable:
                    continue
                finally:
                    extensions.cache_clear()
                    greedy_sizes.cache_clear()
                if rows[0]["trajectory_id"] in seen or any(r["prompt_id"] in forbidden for r in rows):
                    continue
                seen.add(rows[0]["trajectory_id"])
                for row in rows:
                    row["split"] = split
                actions.extend(rows)
                trajectories.append(dict(id=rows[0]["trajectory_id"], root=rows[0], actions=[r["action"] for r in rows],
                                         target_size=record["objective"], removals=rows[0]["repair_removals"]))
                made += 1
            if made < wanted:
                raise RuntimeError(f"not enough trajectories for {split} d{d}: {made}/{wanted}")
            print(json.dumps(dict(split=split, dimension=d, trajectories=made, actions=len(actions))), flush=True)
        rng.shuffle(actions)
        for suffix, values in ((split, actions), (split+"_trajectories", trajectories)):
            with gzip.open(args.out / f"{suffix}.jsonl.gz", "wt") as handle:
                for row in values:
                    handle.write(json.dumps(row, separators=(",", ":"))+"\n")
        forbidden.update(r["prompt_id"] for r in actions)
        path = args.out / f"{split}.jsonl.gz"
        manifest["splits"][split] = dict(rows=len(actions), trajectories=len(trajectories),
            repairs=sum(t["removals"] > 0 for t in trajectories),
            multi_removal_repairs=sum(t["removals"] > 1 for t in trajectories),
            kinds=dict(Counter(r["kind"] for r in actions)),
            dimensions=dict(Counter(r["parameters"]["dimension"] for r in actions)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            trajectories_sha256=hashlib.sha256((args.out/f"{split}_trajectories.jsonl.gz").read_bytes()).hexdigest())
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


class Curriculum:
    def __init__(self, cfg):
        self.cfg = cfg
        path = Path(cfg["data"])/"manifest.json"
        self.manifest = m = json.loads(path.read_text())
        self.rows = {s: rows_for(cfg["data"], s) for s in ("train", "validation", "ood")}
        self.groups = defaultdict(list)
        for split in self.rows:
            source = Path(cfg["data"])/f"{split}_trajectories.jsonl.gz"
            if hashlib.sha256(source.read_bytes()).hexdigest() != m["splits"][split]["trajectories_sha256"]:
                raise ValueError("repair trajectory checksum differs")
            if split == "train":
                with gzip.open(source, "rt") as handle:
                    for line in handle:
                        row = json.loads(line)
                        self.groups[row["root"]["parameters"]["dimension"]].append(row)
        self.geometry_ids = {s: {r["source_geometry"] for r in values} for s, values in self.rows.items()}
        if self.geometry_ids["train"] & (self.geometry_ids["validation"] | self.geometry_ids["ood"]):
            raise ValueError("held-out source geometry enters training")
        self.actions = defaultdict(list)
        for row in self.rows["train"]:
            self.actions[row["trajectory_id"]].append(row)
        self.identity = dict(dataset_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             grammar=m["grammar"], root_sampling="uniform dimension, global-scope weighting, repair-biased trajectory",
                             repair_probability=cfg["repair_probability"], global_scope_weight=cfg["global_scope_weight"])
        if not 0 <= cfg["repair_probability"] <= 1 or not 0 < cfg["global_scope_weight"] <= 1:
            raise ValueError("invalid repair or scope sampling weight")
        for values in self.groups.values():
            for row in values:
                actions = sorted(self.actions[row["id"]], key=lambda x: x["trajectory_step"])
                if not actions or [r["action"] for r in actions] != row["actions"]:
                    raise ValueError("expert actions differ from the complete trajectory")

    def sample(self, seed):
        rng = random.Random(seed)
        envs, metadata = [], []

        def choose():
            values = self.groups[rng.choice(sorted(self.groups))]
            scopes = defaultdict(list)
            for row in values:
                params = row["root"]["parameters"]
                global_ref = get_problem("equiangular_lines", dimension=params["dimension"]).reference
                upper = get_problem("equiangular_lines", **params).reference.upper
                scopes[upper >= global_ref.lower].append(row)
            eligible = list(scopes)
            scope = rng.choices(eligible, weights=[1 if key else self.cfg["global_scope_weight"] for key in eligible])[0]
            values = scopes[scope]
            repairs = [r for r in values if r["removals"] > 0]
            if repairs and rng.random() < self.cfg["repair_probability"]:
                values = repairs
            return rng.choice(values)

        for _ in range(self.cfg["roots_per_rank"]):
            row = choose()
            env = environment({**row["root"], "remaining": self.cfg["search"]["horizon"],
                               "horizon": self.cfg["search"]["horizon"]})
            envs.append(env)
            metadata.append(dict(dimension=env.problem.dimension, alpha=env.problem.alpha_spec,
                initial_size=len(env.state.matrix), source_size=row["target_size"],
                source_geometry=row["root"]["source_geometry"], root_mode="repair" if row["removals"] else "construction",
                repair_removals=row["removals"]))
        experts = [rng.choice(self.actions[choose()["id"]]) for _ in range(self.cfg["expert_actions_per_rank"])]
        return envs, experts, metadata

    def fixed_probes(self, options):
        return fixed_probe_manifest(self.rows, self.cfg, options, self.identity, self.geometry_ids["train"])

    def sample_group_roots(self, seed, count):
        """Choose repair/construction first, then dimension/angle; use train states only."""
        if type(count) is not int or count < 1:
            raise ValueError("positive group-root count required")
        if not hasattr(self, "group_states"):
            groups = defaultdict(lambda: defaultdict(list))
            uppers = {}
            for row in self.rows["train"]:
                if row["kind"] == "STOP":
                    continue
                d, alpha = row["parameters"]["dimension"], str(angle_key(row["parameters"]["alpha"]))
                current = len(row["solution"]["seidel"])
                best = len(row.get("best_solution",row["solution"])["seidel"])
                # A solved incumbent cannot provide cardinality learning signal.
                if (d,alpha) not in uppers:
                    uppers[(d,alpha)] = get_problem("equiangular_lines", **row["parameters"]).reference.upper
                upper = uppers[(d,alpha)]
                if upper is not None and best >= upper:
                    continue
                phase = "repair" if current < best or row["kind"] == "REMOVE" else "construction"
                groups[phase][(d,alpha)].append(row)
            self.group_states = dict(groups)
        rng = random.Random(seed)
        envs, metadata = [], []
        phases = sorted(self.group_states)
        if not phases:
            raise ValueError("no unsolved training states for grouped rollouts")
        for _ in range(count):
            phase = rng.choice(phases)
            groups = self.group_states[phase]
            row = rng.choice(groups[rng.choice(sorted(groups))])
            root = {**row, "remaining": self.cfg["search"]["horizon"], "horizon": self.cfg["search"]["horizon"]}
            env = environment(root)
            envs.append(env)
            metadata.append(dict(example_id=row["example_id"],trajectory_id=row["trajectory_id"],
                dimension=env.problem.dimension,alpha=env.problem.alpha_spec,
                initial_size=env.info()["best_objective"],current_size=env.info()["objective"],
                source_size=row["source_size"],source_geometry=row["source_geometry"],
                root_mode=phase))
        return envs, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witnesses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-trajectories", type=int, default=64)
    parser.add_argument("--eval-trajectories", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261027)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
