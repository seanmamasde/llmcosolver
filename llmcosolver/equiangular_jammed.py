"""Strict jammed EQL roots, compact observations, and failure-gated teachers."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random

from extremal import SignEnv, get_problem
from extremal.sign_env import SYSTEM
from extremal.problems.equiangular_lines.extension import greedy_sizes
from .equiangular_sft import digest
from .geometry import seidel_key
from .repair_planning import observe, set_context

LEGACY_PROMPT = "lossless_sign_strings_v1"
REPAIR_PROMPT = "repair_cycles_status_v2"


class JammedSignEnv(SignEnv):
    """Lossless sign strings keep96-line states within a practical token budget."""
    prompt_version = LEGACY_PROMPT
    planning_context = None

    def planning_info(self):
        if self.prompt_version != REPAIR_PROMPT:
            return None
        s, ext = self.state, self._extensions()
        sizes = greedy_sizes(s.matrix, self.problem.alpha, self.problem.dimension)
        bound = None
        if sizes is not None:
            allowed = (ext.rows[:, :len(s.pending)] == s.pending).all(axis=1) if s.pending else slice(None)
            choices = sizes[allowed]
            bound = len(s.matrix)+(int(choices.max()) if len(choices) else 0)
        lower, upper = self.global_reference.lower, self.problem.reference.upper
        proven = upper is not None and len(s.best) >= upper
        goal = (self.global_reference.optimal if self.global_reference.optimal is not None else
                lower+1 if lower is not None else len(s.best)+1)
        goal = max(goal, len(s.best)+1) if not proven else None
        if goal is not None and upper is not None:
            goal = min(goal, upper)
        key = None if s.pending else json.dumps(self.problem.parameters(),sort_keys=True).encode()+b"\0"+seidel_key(s.matrix)
        return dict(geometry_key=key, current_size=len(s.matrix), best_size=len(s.best),
                    published_lower_bound=lower, certified_upper_bound=upper, next_goal=goal,
                    search_scope=self.problem.reference.scope,
                    proven_optimum=proven, jammed=not s.pending and not len(ext.rows),
                    completion_lower_bound=bound, remaining_turns=s.remaining)

    def set_planning_context(self, context):
        if (context["current_size"] != len(self.state.matrix) or context["best_size"] != len(self.state.best)
                or context["remaining_turns"] != self.state.remaining
                or type(context["inference_calls_remaining"]) is not int or context["inference_calls_remaining"] < 0):
            raise ValueError("planning status must describe the actual state and budget")
        self.planning_context = dict(context)

    def reset(self, **kwargs):
        self.planning_context = None
        return super().reset(**kwargs)

    def step(self, action):
        self.planning_context = None
        return super().step(action)

    def limit_budget(self, turns):
        self.planning_context = None
        super().limit_budget(turns)

    def messages(self, candidate_limit=64):
        messages = super().messages(candidate_limit)
        body = json.loads(messages[1]["content"])
        body["seidel_lower_signs"] = ["".join("+" if x == 1 else "-" for x in row) for row in body.pop("seidel_lower")]
        system = SYSTEM.replace("seidel_lower[i] lists S[i][0..i-1].",
                                "seidel_lower_signs[i] is the string S[i][0..i-1]: '+' means1 and '-' means-1. No entries are omitted.")
        if self.prompt_version == REPAIR_PROMPT:
            status = self.planning_context
            if status is None:
                info = self.planning_info()
                status = {k:v for k,v in info.items() if k != "geometry_key"}
            body["repair_status"] = status
            system += (" A jammed configuration has no direct ADD, but REMOVE can start another repair."
                       " Use repeated repairs while a better configuration is still sought and budget remains."
                       " Matching a published lower bound does not prove optimality."
                       " next_goal is the next milestone, not a success cap."
                       " STOP abandons this branch; only proven_optimum certifies that no larger set is possible"
                       " within the stated scope. Avoid spending budget restoring an unchanged geometry without improving best_size."
                       " completion_lower_bound certifies a reachable size, but a smaller lower bound does not prove impossibility.")
        return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(body, separators=(",", ":"))}]


def environment(row):
    env = JammedSignEnv(get_problem("equiangular_lines", **row["parameters"]),
                        horizon=row["horizon"], max_lines=row["max_points"])
    env.prompt_version = row.get("prompt_version", LEGACY_PROMPT)
    if env.prompt_version not in (LEGACY_PROMPT, REPAIR_PROMPT):
        raise ValueError("unsupported jammed prompt version")
    env.reset(options={"seidel": row["solution"]["seidel"], "pending": row.get("pending", ()),
                       "best": row.get("best_solution", row["solution"])["seidel"],
                       "initial_size": row.get("initial_size", len(row["solution"]["seidel"]))})
    env.limit_budget(row["remaining"])
    if row.get("planning_context") is not None:
        env.set_planning_context(row["planning_context"])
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
    result, history = [], {}
    for index, action in enumerate(actions):
        status, history, _ = observe(env, history)
        context = set_context(env, status, remaining=root.get("decision_budget",256)-index,
                              budget_kind="trajectory_decisions")
        row = {**root, "solution": {"seidel": [list(r) for r in env.state.matrix], "alpha": env.problem.alpha_spec},
               "pending": list(env.state.pending), "best_solution": env.best_solution(),
               "initial_size": initial, "remaining": env.state.remaining, "action": action,
                "kind": action["action"], "on_policy": False}
        if context is not None:
            row.update(planning_context=context,
                       continuation_checkpoint=bool(status["jammed"] and target_size>status["best_size"] and action["action"]=="REMOVE"))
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
    """Use a teacher only after all completed attempts miss its verified target."""
    if len(groups) != len(roots):
        raise ValueError("one group result required per training root")
    return [r["trajectory_id"] for g, r in zip(groups, roots, strict=True)
            if g["complete"] and max(g["best_sizes"]) < r.get("teacher_target", g["initial_size"]+1)]


class Curriculum:
    def __init__(self, cfg):
        self.cfg = cfg
        directory = Path(cfg["data"])
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if self.manifest.get("format") not in ("equiangular.strict-jammed.v1","equiangular.repair-cycles.v2") or self.manifest.get("max_points") != 96:
            raise ValueError("expected the96-line strict jammed data contract")
        self.prompt_version = self.manifest.get("prompt_version", LEGACY_PROMPT)
        self.repair_cycles = self.prompt_version == REPAIR_PROMPT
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
                    if self.repair_cycles and (row.get("prompt_version") != REPAIR_PROMPT or
                        not value.get("budget_variants") or any(type(b) is not int or not
                        value["required_turns"] <= b <= row["horizon"] for b in value["budget_variants"])):
                        raise ValueError("repair teachers require verified feasible budget variants")
                    self.groups[value["root"]["parameters"]["dimension"]][value["source_geometry"]].append(value)
                    self.by_id[value["id"]] = value
        exact_roots = {s: {digest(v["root"]) for v in ts} for s,ts in self.trajectories.items()}
        if exact_roots["train"] & (exact_roots["validation"] | exact_roots["ood"]):
            raise ValueError("held-out exact root appears in training")
        if geometries["train"] & (geometries["validation"] | geometries["ood"]):
            raise ValueError("held-out geometry appears in training")
        self.identity = {"dataset_manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
                         "root_sampling": "strict_jammed_dimension_then_geometry_then_root"+("_verified_budget" if self.repair_cycles else ""),
                         "teacher": "same_root_after_complete_target_miss" if self.repair_cycles else "same_root_after_complete_failure",
                         "prompt": self.prompt_version, "capacity": 96}
        self.teacher_cache = {}

    def sample(self, seed):
        rng = random.Random(seed)
        envs, metadata = [], []
        for _ in range(self.cfg["roots_per_rank"]):
            d = rng.choice(sorted(self.groups))
            bank = self.groups[d]
            row = rng.choice(bank[rng.choice(sorted(bank))])
            root = dict(row["root"])
            if getattr(self,"repair_cycles",False):
                root.update(prompt_version=REPAIR_PROMPT,remaining=rng.choice(row["budget_variants"]))
            env = environment(root)
            require_jammed(env)
            envs.append(env)
            metadata.append({"trajectory_id": row["id"], "dimension": d, "alpha": env.problem.alpha_spec,
                             "initial_size": len(env.state.matrix), "current_size": len(env.state.matrix),
                             "source_size": row["target_size"], "source_geometry": row["source_geometry"],
                              "root_mode": "strict_jammed", "legal_lines": 0})
            if getattr(self,"repair_cycles",False):
                metadata[-1].update(teacher_target=row["target_size"],remaining_budget=root["remaining"])
        return envs, metadata

    def teachers(self, groups, roots, seed):
        ids = failed_teacher_ids(groups, roots)
        paths = []
        for group, metadata in zip(groups, roots, strict=True):
            if not failed_teacher_ids([group],[metadata]):
                continue
            ident = metadata["trajectory_id"]
            budget = metadata.get("remaining_budget")
            key = (ident,budget) if getattr(self,"repair_cycles",False) else ident
            if key not in self.teacher_cache:
                t = self.by_id[ident]
                if len(self.teacher_cache) >= 16:
                    self.teacher_cache.pop(next(iter(self.teacher_cache)))
                root = dict(t["root"])
                if getattr(self,"repair_cycles",False):
                    root.update(prompt_version=REPAIR_PROMPT,remaining=budget)
                self.teacher_cache[key] = teacher_rows(root, t["actions"], t["target_size"])
            paths.append(self.teacher_cache[key])
        rng = random.Random(seed)
        limit = self.cfg["expert_actions_per_rank"]
        # Keep the first REMOVE of each failed root represented; sample the
        # remaining path decisions instead of updating on unrelated witnesses.
        first = [r for path in paths for i,r in enumerate(path) if i==0 or r.get("continuation_checkpoint")]
        remainder = [r for path in paths for i,r in enumerate(path) if i and not r.get("continuation_checkpoint")]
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
