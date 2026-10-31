"""Strict jammed EQL roots, compact observations, and failure-gated teachers."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

from extremal import SignEnv, get_problem
from extremal.sign_env import SYSTEM
from .equiangular_sft import digest


class JammedSignEnv(SignEnv):
    """Lossless sign strings keep96-line states within a practical token budget."""
    def messages(self, candidate_limit=64):
        messages = super().messages(candidate_limit)
        body = json.loads(messages[1]["content"])
        body["seidel_lower_signs"] = ["".join("+" if x == 1 else "-" for x in row) for row in body.pop("seidel_lower")]
        system = SYSTEM.replace("seidel_lower[i] lists S[i][0..i-1].",
                                "seidel_lower_signs[i] is the string S[i][0..i-1]: '+' means1 and '-' means-1. No entries are omitted.")
        return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(body, separators=(",", ":"))}]


def environment(row):
    env = JammedSignEnv(get_problem("equiangular_lines", **row["parameters"]),
                        horizon=row["horizon"], max_lines=row["max_points"])
    env.reset(options={"seidel": row["solution"]["seidel"], "pending": row.get("pending", ()),
                       "best": row.get("best_solution", row["solution"])["seidel"],
                       "initial_size": row.get("initial_size", len(row["solution"]["seidel"]))})
    env.limit_budget(row["remaining"])
    return env


def require_jammed(env):
    if env.state.pending or env.state.matrix != env.state.best or not len(env.state.matrix):
        raise ValueError("jammed root must be a nonempty complete configuration with its own incumbent")
    if env.info()["legal_lines"] != 0 or env.info()["best_objective"] >= env.max_lines:
        raise ValueError("root must have no mathematical extension, not just hit the capacity")


def teacher_rows(root, actions, target_size):
    """Recheck an entire teacher path and retain its real intermediate states."""
    env = environment(root)
    require_jammed(env)
    initial = env.info()["best_objective"]
    result = []
    for action in actions:
        row = {**root, "solution": {"seidel": [list(r) for r in env.state.matrix], "alpha": env.problem.alpha_spec},
               "pending": list(env.state.pending), "best_solution": env.best_solution(),
               "initial_size": initial, "remaining": env.state.remaining, "action": action,
               "kind": action["action"], "on_policy": False}
        row["messages"] = [*env.messages(), {"role": "assistant", "content": json.dumps(action, separators=(",", ":"))}]
        row["prompt_id"], row["example_id"] = digest(row["messages"][:-1]), digest(row["messages"])
        parsed = env.parse_action(action)
        if parsed is None or not env.is_legal(parsed) or env.step(parsed)[-1]["invalid_action"]:
            raise ValueError("teacher action failed exact replay")
        result.append(row)
    if env.info()["best_objective"] != target_size or target_size <= initial or not env.problem.verify(env.best_solution()):
        raise ValueError("teacher must exactly verify and strictly improve this root")
    return result


def failed_teacher_ids(groups, roots):
    """Use a teacher only after completed policy attempts fail to beat the root."""
    if len(groups) != len(roots):
        raise ValueError("one group result required per training root")
    return [r["trajectory_id"] for g, r in zip(groups, roots, strict=True)
            if g["complete"] and max(g["best_sizes"]) <= g["initial_size"]]


class Curriculum:
    def __init__(self, cfg):
        self.cfg = cfg
        directory = Path(cfg["data"])
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if self.manifest.get("format") != "equiangular.strict-jammed.v1" or self.manifest.get("max_points") != 96:
            raise ValueError("expected the96-line strict jammed data contract")
        self.trajectories = {}
        for split in ("train", "validation", "ood"):
            path = directory / f"{split}_trajectories.jsonl.gz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["splits"][split]["sha256"]:
                raise ValueError("jammed dataset hash differs")
            with gzip.open(path, "rt") as f:
                self.trajectories[split] = [json.loads(line) for line in f]
        self.groups = defaultdict(lambda: defaultdict(list))
        self.by_id = {}
        geometries = {}
        for split, values in self.trajectories.items():
            if len({v["id"] for v in values}) != len(values):
                raise ValueError("duplicate jammed root IDs")
            geometries[split] = {v["source_geometry"] for v in values}
            for value in values:
                row=value["root"]
                d=row["parameters"]["dimension"]
                if (row["max_points"]!=96 or row.get("pending") or
                    row.get("best_solution",row["solution"])!=row["solution"] or
                    not (2<=d<=17 if split=="train" else 14<=d<=17 if split=="validation" else 18<=d<=20)):
                    raise ValueError("root violates capacity, jammed state, or split scope")
                if split == "train":
                    self.groups[value["root"]["parameters"]["dimension"]][value["source_geometry"]].append(value)
                    self.by_id[value["id"]] = value
        exact_roots = {s: {digest(v["root"]) for v in ts} for s,ts in self.trajectories.items()}
        if exact_roots["train"] & (exact_roots["validation"] | exact_roots["ood"]):
            raise ValueError("held-out exact root appears in training")
        if geometries["train"] & (geometries["validation"] | geometries["ood"]):
            raise ValueError("held-out geometry appears in training")
        self.identity = {"dataset_manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
                         "root_sampling": "strict_jammed_dimension_then_geometry_then_root", "teacher": "same_root_after_complete_failure",
                         "prompt": "lossless_sign_strings_v1", "capacity": 96}
        self.teacher_cache = {}

    def sample(self, seed):
        rng = random.Random(seed)
        envs, metadata = [], []
        for _ in range(self.cfg["roots_per_rank"]):
            d = rng.choice(sorted(self.groups))
            bank = self.groups[d]
            row = rng.choice(bank[rng.choice(sorted(bank))])
            env = environment(row["root"])
            require_jammed(env)
            envs.append(env)
            metadata.append({"trajectory_id": row["id"], "dimension": d, "alpha": env.problem.alpha_spec,
                             "initial_size": len(env.state.matrix), "current_size": len(env.state.matrix),
                             "source_size": row["target_size"], "source_geometry": row["source_geometry"],
                             "root_mode": "strict_jammed", "legal_lines": 0})
        return envs, metadata

    def teachers(self, groups, roots, seed):
        ids = failed_teacher_ids(groups, roots)
        paths = []
        for ident in ids:
            if ident not in self.teacher_cache:
                t = self.by_id[ident]
                if len(self.teacher_cache) >= 16:
                    self.teacher_cache.pop(next(iter(self.teacher_cache)))
                self.teacher_cache[ident] = teacher_rows(t["root"], t["actions"], t["target_size"])
            paths.append(self.teacher_cache[ident])
        rng = random.Random(seed)
        limit = self.cfg["expert_actions_per_rank"]
        # Keep the first REMOVE of each failed root represented; sample the
        # remaining path decisions instead of updating on unrelated witnesses.
        first = [path[0] for path in paths]
        remainder = [r for path in paths for r in path[1:]]
        selected = first[:limit] + rng.sample(remainder, min(len(remainder), max(0, limit-len(first))))
        return selected, {"failed_roots": len(ids), "teacher_actions_available": sum(map(len,paths)),
                          "teacher_actions_selected": len(selected)}

    def fixed_probes(self, options):
        if options.get("interval") != 20 or "time_fraction" in options:
            raise ValueError("jammed probes use a fixed20-round interval")
        cases = []
        selected_counts = {}
        for split in ("train", "validation", "ood"):
            by_d = defaultdict(list)
            for row in self.trajectories[split]:
                by_d[row["root"]["parameters"]["dimension"]].append(row)
            selected = []
            rng = random.Random(options["seed"]+sum(map(ord, split)))
            banks = {}
            for d, rows in by_d.items():
                banks[d] = sorted(rows, key=lambda r: r["id"])
                rng.shuffle(banks[d])
            while len(selected) < options["roots_per_split"][split] and any(banks.values()):
                for d in sorted(banks):
                    if banks[d] and len(selected) < options["roots_per_split"][split]:
                        selected.append(banks[d].pop())
            for value in selected:
                require_jammed(environment(value["root"]))
                p = get_problem("equiangular_lines", **value["root"]["parameters"])
                initial = len(value["root"]["solution"]["seidel"])
                for repeat in range(options.get("repeats", 1)):
                    ident = digest([split, value["id"], repeat])
                    cases.append({"id": ident, "root_id": value["id"], "repeat": repeat, "cohort": split,
                                  "root": value["root"], "dimension": p.dimension, "angle": p.alpha_spec,
                                  "root_bucket": "strict_jammed", "initial_size": initial,
                                  "target_size": initial+1, "target_kind": "improve_jammed_root",
                                  "global_lower": p.global_reference.lower, "global_upper": p.global_reference.upper,
                                  "global_optimum": p.global_reference.optimal, "fixed_angle_upper": p.reference.upper,
                                  "source_geometry": value["source_geometry"], "seed": int(ident[:8],16) % (2**31-1)})
            selected_counts[split] = len(selected)
        return {"format": "fixed-search-probes.v1", "cases": cases, "search": self.cfg["search"],
                "data_identity": self.identity, "evaluation_only": True,
                "unique_roots_per_cohort": selected_counts,
                "selection": "fixed strict jammed roots, balanced by dimension", "target_policy": "initial_size+1"}
