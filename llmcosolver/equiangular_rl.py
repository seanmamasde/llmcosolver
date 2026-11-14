"""EQL curriculum from the frozen SFT geometry split; no held-out witnesses leak."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from extremal import GramEnv, get_problem, load_witnesses
from .episodes import angle_key
from .equiangular_sft import split_records
from .supervised_sft import rows_for


def fixed_probe_manifest(rows_by_split, cfg, options, data_identity, train_geometry_ids=None):
    """Freeze exact roots from the existing full-witness geometry partitions."""
    from .search_probes import digest

    allowed = {"interval", "time_fraction", "max_seconds", "seed", "roots_per_split", "min_root_points", "save_slots", "repeats", "per_root_seconds", "retain_traces"}
    if set(options)-allowed or set(options["roots_per_split"])-{"train", "validation", "ood"}:
        raise ValueError("unknown fixed-probe configuration")
    if type(options.get("retain_traces", False)) is not bool:
        raise ValueError("retain_traces must be a boolean")
    if ("interval" in options) == ("time_fraction" in options):
        raise ValueError("choose exactly one of a probe interval or a wall-time fraction")
    if ("interval" in options and (type(options["interval"]) is not int or options["interval"] < 1)
            or "time_fraction" in options and not 0 < options["time_fraction"] < 1
            or options["max_seconds"] is not None and (
                not math.isfinite(options["max_seconds"]) or options["max_seconds"] <= 0)):
        raise ValueError("positive fixed-probe schedule and walltime budget required")
    if type(options.get("save_slots", 2)) is not int or options.get("save_slots", 2) < 1:
        raise ValueError("at least one probe result slot is required")
    if type(options.get("min_root_points", 1)) is not int or options.get("min_root_points", 1) < 0:
        raise ValueError("minimum probe root size must be nonnegative")
    if options.get("per_root_seconds") is not None and (
            not math.isfinite(options["per_root_seconds"]) or options["per_root_seconds"] <= 0):
        raise ValueError("positive per-root probe deadline required")
    seed = options["seed"]

    def normalized(row):
        value = dict(parameters=row["parameters"], solution=row["solution"],
                     horizon=cfg["search"]["horizon"], remaining=cfg["search"]["horizon"],
                     max_points=row["max_points"])
        if "pending" in row:
            value["pending"] = row["pending"]
        if "best_solution" in row:
            value.update(best_solution=row["best_solution"], initial_size=row["initial_size"])
        return value

    train_states = {digest(normalized(row)) for row in rows_by_split["train"]}
    train_geometries = set(train_geometry_ids) if train_geometry_ids is not None else {
        row["source_geometry"] for row in rows_by_split["train"]}
    cases, split_details = [], {}
    for split in ("train", "validation", "ood"):
        count = options["roots_per_split"].get(split, 0)
        if type(count) is not int or count < 0:
            raise ValueError("probe counts must be nonnegative integers")
        if count == 0:
            continue
        candidates = {}
        for row in rows_by_split[split]:
            initial, target = len(row.get("best_solution", row["solution"])["seidel"]), row["source_size"]
            if not options.get("min_root_points", 1) <= initial < target <= row["max_points"]:
                continue
            root = normalized(row)
            root_id = digest(root)
            if split != "train" and (root_id in train_states or row["source_geometry"] in train_geometries):
                continue
            item = dict(root=root, root_id=root_id, row=row, initial=initial, target=target)
            old = candidates.get(root_id)
            if old is None or (-target, row["source_geometry"], row["example_id"]) < (
                    -old["target"], old["row"]["source_geometry"], old["row"]["example_id"]):
                candidates[root_id] = item
        if len(candidates) < count:
            raise ValueError(f"not enough distinct eligible {split} probe roots: {len(candidates)} < {count}")
        groups = defaultdict(lambda: defaultdict(list))
        for item in candidates.values():
            row = item["row"]
            bucket = "early" if 3*item["initial"] <= item["target"] else "middle" if 3*item["initial"] <= 2*item["target"] else "near"
            item["bucket"] = bucket
            groups[row["parameters"]["dimension"]][(str(angle_key(row["parameters"]["alpha"])), bucket)].append(item)
        rng = random.Random(seed+{"train": 0, "validation": 100003, "ood": 200006}[split])
        dimensions = sorted(groups)
        rng.shuffle(dimensions)
        order, cursors = {}, defaultdict(int)
        for dimension in dimensions:
            order[dimension] = sorted(groups[dimension])
            rng.shuffle(order[dimension])
            for values in groups[dimension].values():
                values.sort(key=lambda v: digest([seed, split, v["root_id"]]))
        selected = []
        while len(selected) < count:
            for dimension in dimensions:
                keys = order[dimension]
                for _ in keys:
                    key = keys[cursors[dimension] % len(keys)]
                    cursors[dimension] += 1
                    if groups[dimension][key]:
                        selected.append(groups[dimension][key].pop())
                        break
                if len(selected) == count:
                    break
        for item in selected:
            row = item["row"]
            problem = get_problem("equiangular_lines", **row["parameters"])
            upper = problem.reference.upper
            global_ref = problem.global_reference
            case_id = digest([split, item["root_id"]])
            case_seed = int(digest([seed, case_id])[:8], 16) % (2**31-1)
            cases.append(dict(id=case_id, cohort=split, root={**item["root"], "seed": case_seed},
                dimension=row["parameters"]["dimension"], angle=row["parameters"]["alpha"],
                root_bucket=item["bucket"], initial_size=item["initial"], target_size=item["target"],
                target_kind="proven_fixed_angle_optimum" if upper == item["target"] else "verified_witness_size",
                fixed_angle_upper=upper, global_lower=global_ref.lower, global_upper=global_ref.upper,
                global_optimum=global_ref.optimal, source_geometry=row["source_geometry"], source_example=row["example_id"],
                seed=case_seed))
        split_details[split] = dict(selected=count, eligible_unique_states=len(candidates),
                                   dimensions=sorted({item["row"]["parameters"]["dimension"] for item in selected}))
    if not cases:
        raise ValueError("at least one fixed probe root is required")
    repeats = options.get("repeats", 1)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("positive probe repeats required")
    if repeats > 1:
        cases = [dict(c, id=digest([c["id"], repeat]), root_id=c["id"], repeat=repeat,
                      seed=(c["seed"]+repeat*100003) % (2**31-1)) for c in cases for repeat in range(repeats)]
    return dict(format="fixed-search-probes.v1", seed=seed, search=cfg["search"],
                data_identity=data_identity, cohorts=split_details, cases=cases,
                selection="dimension round-robin, then angle/prefix bucket; stable hash within buckets",
                split_policy="source full-witness geometry split; held-out exact roots exclude normalized SFT training states",
                search_policy="same hybrid tree search as training; synthetic fallback explicitly measured",
                target_policy="verified source witness size; optimal only if matching rigorous fixed-angle upper",
                evaluation_only=True)


class Curriculum:
    def __init__(self, cfg):
        self.cfg = cfg
        manifest_path = Path(cfg["data"]) / "manifest.json"
        self.manifest = manifest = json.loads(manifest_path.read_text())
        source_hash = hashlib.sha256(Path(cfg["witnesses"]).read_bytes()).hexdigest()
        if source_hash != manifest["source_sha256"]:
            raise ValueError("RL witnesses differ from the frozen SFT source")
        records = [r for r in load_witnesses("equiangular_lines", cfg["witnesses"], verify=True,
            dimension_range=(manifest["train_dimensions"][0], manifest["eval_dimensions"][1]))
            if any(angle_key(r["solution"]["alpha"]) == angle_key(a) for a in manifest["angle_grid"])]
        partitions = split_records(records, manifest["train_dimensions"], manifest["eval_dimensions"], manifest["seed"])
        self.geometry_ids = {split: {r["geometry_class"] for r in rows} for split, rows in partitions.items()}
        self.groups = defaultdict(lambda: defaultdict(list))
        train_ids = {r["geometry_class"] for r in partitions["train"]}
        for row in partitions["train"]:
            self.groups[row["parameters"]["dimension"]][str(angle_key(row["solution"]["alpha"]))].append(row)
        self.rows = {split: rows_for(cfg["data"], split) for split in ("train", "validation", "ood")}
        if any(row["source_geometry"] not in self.geometry_ids[split] for split, rows in self.rows.items() for row in rows):
            raise ValueError("action data do not match the frozen full-witness split")
        if any(r["source_geometry"] not in train_ids for r in self.rows["train"]):
            raise ValueError("expert SFT split differs from the RL geometry split")
        held = {r["geometry_class"] for s in ("validation", "ood") for r in partitions[s]}
        if train_ids & held:
            raise ValueError("held-out full geometry appears in RL training")
        self.experts = defaultdict(lambda: defaultdict(list))
        for row in self.rows["train"]:
            self.experts[row["parameters"]["dimension"]][row["kind"]].append(row)
        self.identity = dict(source_sha256=source_hash,
            dataset_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            split_seed=manifest["seed"], train_dimensions=manifest["train_dimensions"],
            eval_dimensions=manifest["eval_dimensions"], angle_grid=manifest["angle_grid"],
            train_geometry_ids_sha256=hashlib.sha256(json.dumps(sorted(train_ids)).encode()).hexdigest(),
            geometries={s: len({r["geometry_class"] for r in rows}) for s, rows in partitions.items()},
            root_mixture=cfg["root_mixture"], expert_kind_weights=cfg["expert_kind_weights"],
            root_sampling="uniform dimension then available angle then training witness; signed permutations",
            max_points=manifest["max_points"], grammar=manifest["grammar"], prompt_version=manifest["prompt_version"])

    def sample(self, seed):
        rng = random.Random(seed)
        environments, metadata = [], []
        for _ in range(self.cfg["roots_per_rank"]):
            dimension = rng.choice(sorted(self.groups))
            angles = self.groups[dimension]
            record = rng.choice(angles[rng.choice(sorted(angles))])
            matrix = record["solution"]["seidel"]
            n = len(matrix)
            order = list(range(n))
            rng.shuffle(order)
            signs = [rng.choice((-1, 1)) for _ in order]
            modes = self.cfg["root_mixture"]
            mode = rng.choices(list(modes), weights=list(modes.values()))[0]
            count = 0 if mode == "empty" else max(0, n-rng.randint(1, min(n, 4))) if mode == "near_witness" else rng.randrange(n)
            solution = dict(alpha=record["solution"]["alpha"], seidel=[
                [matrix[a][b]*signs[i]*signs[j] for j, b in enumerate(order[:count])]
                for i, a in enumerate(order[:count])])
            env = GramEnv(get_problem("equiangular_lines", dimension=dimension, alpha=solution["alpha"]),
                          horizon=self.cfg["search"]["horizon"], max_points=self.manifest["max_points"])
            env.reset(seed=seed, options={"solution": solution})
            environments.append(env)
            metadata.append(dict(dimension=dimension, alpha=solution["alpha"], initial_size=count,
                source_size=n, source_geometry=record["geometry_class"], root_mode=mode))
        experts = []
        for _ in range(self.cfg["expert_actions_per_rank"]):
            kinds = self.experts[rng.choice(sorted(self.experts))]
            weights = self.cfg["expert_kind_weights"]
            available = [k for k in kinds if weights.get(k, 0) > 0]
            kind = rng.choices(available, weights=[weights[k] for k in available])[0]
            experts.append(rng.choice(kinds[kind]))
        return environments, experts, metadata

    def fixed_probes(self, options):
        return fixed_probe_manifest(self.rows, self.cfg, options, self.identity, self.geometry_ids["train"])
