"""Pinned, evaluation-only additions for an explicitly requested probe revision."""

from dataclasses import asdict
import json
from pathlib import Path
import time

from llmcosolver.equiangular_jammed import REPAIR_PROMPT, environment, require_jammed
from llmcosolver.api import SearchConfig
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import bind_probe_state, digest, due_cohorts
from llmcosolver.supervised_sft import atomic_json


def load_revision(cfg):
    spec = cfg.get("probe_revision")
    if spec is None:
        return None
    path = Path(spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError("probe revision checksum differs")
    revision = json.loads(path.read_text())
    if revision["format"] not in ("jammed-probe-revision.v1", "jammed-probe-revision.v2", "jammed-probe-revision.v3", "jammed-probe-revision.v4"):
        raise ValueError("unsupported probe revision")
    if cfg["probe"] not in (revision["previous_options"], revision["options"]):
        raise ValueError("probe options differ from the requested revision")
    return revision


def resume_probe_runtime(trainer, identity, revision):
    """Permit only the pinned runtime change; all training identity fields must agree."""
    old = trainer.data_state
    if revision and revision["format"] in ("jammed-probe-revision.v3","jammed-probe-revision.v4"):
        allowed = ({"curriculum", "teacher", "runtime_sha256"} if revision["format"].endswith("v3") else
                   {"runtime_sha256","probe_interval","probe_schedule"})
        if (digest(old) != revision["previous_training_identity_sha256"] or
            digest(identity) != revision["training_identity_sha256"] or
            {k:v for k,v in old.items() if k not in allowed} !=
            {k:v for k,v in identity.items() if k not in allowed}):
            raise ValueError("repair curriculum resume contract changed")
        if trainer.pending_probe is not None:
            raise ValueError("complete the pending old probe before changing curriculum")
        return
    if (revision is None or digest(old) != revision["previous_training_identity_sha256"]
            or identity["runtime_sha256"] != revision["runtime_sha256"]
            or {**old, "runtime_sha256": identity["runtime_sha256"]} != identity):
        raise ValueError("jammed resume contract changed")


def revision_manifest(curriculum, cfg, revision):
    if revision and revision["format"] == "jammed-probe-revision.v4":
        previous,manifest=revision["previous_manifest"],revision["manifest"]
        if digest(previous)!=revision["previous_evaluation_state"]["manifest_sha256"]:
            raise ValueError("probe revision base manifest differs")
        common=lambda m:{k:v for k,v in m.items() if k not in ("cases","unique_roots_per_cohort","search_by_cohort","rotation_cycle")}
        if (common(previous)!=common(manifest) or manifest["data_identity"]!=curriculum.identity or
                manifest["cases"][:len(previous["cases"])]!=previous["cases"]):
            raise ValueError("OOD schedule revision must preserve original cases, roots, seeds and training data")
        options=cfg["probe"]
        expected={"train":100,"validation":100,"ood":25,"ood_frontier":25}
        if (options.get("start_round")!=600 or options.get("interval")!=25 or options.get("cohort_intervals")!=expected or
                options["max_seconds"] is not None or options.get("per_root_seconds") is not None or not options.get("retain_traces")):
            raise ValueError("expected full-budget OOD25/train-validation100 schedule starting at600")
        due_cohorts(600,options)
        cycle=manifest.get("rotation_cycle",1)
        if type(cycle) is not int or cycle<1:raise ValueError("invalid frontier rotation cycle")
        base=asdict(SearchConfig(**previous["search"]))
        if set(manifest.get("search_by_cohort",{}))!={"ood","ood_frontier"}:
            raise ValueError("only OOD cohorts may receive additional search budgets")
        for value in manifest["search_by_cohort"].values():
            search=asdict(SearchConfig(**value))
            allowed={"expansions","max_nodes","resamples","lookahead"}
            if any(search[k]!=base[k] for k in base.keys()-allowed) or any(search[k]<base[k] for k in allowed):
                raise ValueError("OOD revision may only increase search budgets")
        cases=manifest["cases"]
        if len({c["id"] for c in cases})!=len(cases):raise ValueError("duplicate probe case ID")
        checked={}
        for case in cases[len(previous["cases"]):]:
            slot=case.get("rotation_slot")
            if slot is not None and (type(slot) is not int or not 0<=slot<cycle):
                raise ValueError("invalid frontier rotation slot")
            if (case["cohort"]!="ood_frontier" or case["dimension"] not in (18,19,20) or
                case["dimension"]!=case["root"]["parameters"]["dimension"] or case["root"]["max_points"]!=96 or
                case["root"]["horizon"]!=192 or case["root"]["remaining"]!=192 or
                case["root"].get("initial_size",case["initial_size"])!=case["initial_size"] or
                case["target_size"]!=case["initial_size"]+1 or case["target_kind"]!="improve_jammed_root" or
                case["root"].get("prompt_version")!=REPAIR_PROMPT or case.get("global_optimum") is not None):
                raise ValueError("invalid additional OOD frontier case")
            if case["root_id"] in checked and checked[case["root_id"]]!=case["root"]:
                raise ValueError("frontier repeats disagree on their root")
            if case["root_id"] not in checked:
                env=environment(case["root"])
                require_jammed(env)
                if (not env.problem.verify(env.best_solution()) or len(env.state.matrix)!=case["initial_size"] or
                    case["global_lower"]!=env.global_reference.lower or case["global_upper"]!=env.global_reference.upper or
                    case["fixed_angle_upper"]!=env.problem.reference.upper or case["angle"]!=env.problem.alpha_spec):
                    raise ValueError("invalid frontier witness or published bound")
                checked[case["root_id"]]=case["root"]
        counts={s:len({c["root_id"] for c in cases if c["cohort"]==s}) for s in expected}
        if counts!=manifest["unique_roots_per_cohort"] or counts!=options["roots_per_split"]:
            raise ValueError("frontier root counts differ")
        for ident in checked:
            rows=[c for c in cases if c["cohort"]=="ood_frontier" and c["root_id"]==ident]
            if (len(rows)!=options["repeats"] or len({c["seed"] for c in rows})!=len(rows) or
                    len({c.get("rotation_slot") for c in rows})!=1):
                raise ValueError("every frontier root requires distinct repeat seeds")
        return manifest
    if revision and revision["format"] == "jammed-probe-revision.v3":
        previous, manifest = revision["previous_manifest"], revision["manifest"]
        expected = {**previous, "data_identity":curriculum.identity,
                    "search":{**previous["search"], "repair_planning":True},
                    "cases":[{**case,"root":{**case["root"],"prompt_version":REPAIR_PROMPT}}
                             for case in previous["cases"]]}
        if (digest(previous) != revision["previous_evaluation_state"]["manifest_sha256"] or
                manifest != expected or revision["options"] != revision["previous_options"] or
                manifest["unique_roots_per_cohort"] != cfg["probe"]["roots_per_split"] or
                cfg["probe"]["max_seconds"] is not None or cfg["probe"].get("per_root_seconds") is not None):
            raise ValueError("repair revision must preserve all probe cases, seeds, targets and budgets")
        SearchConfig(**manifest["search"])
        return manifest
    options = revision["previous_options"] if revision else cfg["probe"]
    base = curriculum.fixed_probes(options)
    base["rollout"] = dict(context=cfg["context"], new_tokens=cfg["new_tokens"],
                           candidate_limit=cfg["candidate_limit"], sampling="temperature=1,top_p=1,top_k=all")
    if revision is None:
        return base
    manifest = revision["manifest"]
    search_revision = revision["format"] == "jammed-probe-revision.v2"
    if search_revision:
        previous = revision["previous_manifest"]
        if digest(previous) != revision["previous_evaluation_state"]["manifest_sha256"]:
            raise ValueError("probe revision base manifest differs")
        common = lambda value: {k:v for k,v in value.items() if k not in ("cases","unique_roots_per_cohort","search")}
        if (base["cases"] != previous["cases"][:len(base["cases"])] or common(base) != common(previous)):
            raise ValueError("probe predecessor differs from the unchanged curriculum")
        if {k:v for k,v in manifest.items() if k != "search"} != {k:v for k,v in previous.items() if k != "search"}:
            raise ValueError("search revision must preserve every case, seed and target")
        old_search = asdict(SearchConfig(**previous["search"]))
        new_search = asdict(SearchConfig(**manifest["search"]))
        allowed = {"lookahead","children","overgenerate","expansions","max_nodes","frontier_from_root"}
        if any(old_search[k] != new_search[k] for k in old_search.keys()-allowed):
            raise ValueError("revision may only change search budgets and frontier traversal")
        if (any(new_search[k] < old_search[k] for k in ("lookahead","children","expansions","max_nodes"))
                or new_search["children"]*new_search["overgenerate"] < old_search["children"]*old_search["overgenerate"]):
            raise ValueError("search revision must not reduce search or proposal budgets")
        base = previous
    if digest(base) != revision["previous_evaluation_state"]["manifest_sha256"]:
        raise ValueError("probe revision base manifest differs")
    if (manifest["cases"][:len(base["cases"])] != base["cases"]
            or {k: v for k, v in manifest.items() if k not in ("cases", "unique_roots_per_cohort") and not (search_revision and k == "search")}
            != {k: v for k, v in base.items() if k not in ("cases", "unique_roots_per_cohort") and not (search_revision and k == "search")}):
        raise ValueError("probe revision must preserve existing cases and semantics")
    cases = manifest["cases"]
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate probe case ID")
    checked = {}
    for case in cases[len(base["cases"]):]:
        if (case["cohort"] != "ood" or case["dimension"] not in (18, 19, 20)
                or case["dimension"] != case["root"]["parameters"]["dimension"]
                or case["target_kind"] != "improve_jammed_root"
                or case["target_size"] != case["initial_size"] + 1
                or case["global_optimum"] is not None
                or case["root"]["max_points"] != 96
                or case["root"]["horizon"] != 192 or case["root"]["remaining"] != 192):
            raise ValueError("probe revision may only append open-dimension repair cases")
        if case["root_id"] in checked and checked[case["root_id"]] != case["root"]:
            raise ValueError("probe repeats disagree on their root")
        if case["root_id"] not in checked:
            env = environment(case["root"])
            if not env.problem.verify(env.best_solution()) or env.info()["best_objective"] != case["initial_size"]:
                raise ValueError("invalid additional probe witness")
            require_jammed(env)
            if case["global_lower"] != env.problem.global_reference.lower:
                raise ValueError("additional probe lower bound differs")
            checked[case["root_id"]] = case["root"]
    for root_id in checked:
        repeats = [c for c in cases if c["root_id"] == root_id]
        if (len(repeats) != cfg["probe"]["repeats"]
                or len({c["seed"] for c in repeats}) != len(repeats)):
            raise ValueError("probe revision must evaluate every root with distinct repeat seeds")
    counts = {s: len({c["root_id"] for c in cases if c["cohort"] == s}) for s in ("train", "validation", "ood")}
    if counts != manifest["unique_roots_per_cohort"] or counts != cfg["probe"]["roots_per_split"]:
        raise ValueError("probe revision root counts differ")
    world = len(cfg["nodes"]) * cfg["gpus_per_node"]
    if cfg["probe"]["max_seconds"] is None:
        if cfg["probe"].get("per_root_seconds") is not None:
            raise ValueError("budget-only probes cannot have a per-root time limit")
    else:
        needed = ((len(cases) + world - 1) // world) * cfg["probe"]["per_root_seconds"] + 300
        if cfg["probe"]["max_seconds"] < needed:
            raise ValueError("probe revision budget cannot cover all cases")
    return manifest


def bind_revision(trainer, manifest, options, output, revision, *, write=True):
    """Archive the previous probe identity and retain all earlier trace/results files."""
    previous = trainer.evaluation_state
    changed = bool(revision and previous and previous.get("manifest_sha256") != digest(manifest))
    if changed:
        if previous != revision["previous_evaluation_state"]:
            raise ValueError("unrecognized previous probe identity")
        if write:
            directory = Path(output) / "probes"
            path = directory / "manifest.json"
            existing = json.loads(path.read_text())
            if digest(existing) not in (previous["manifest_sha256"], digest(manifest)):
                raise ValueError("persisted probe manifest is not the requested predecessor")
            archive = directory / "revisions" / previous["manifest_sha256"]
            if digest(existing) == previous["manifest_sha256"]:
                atomic_json(archive / "manifest.json", existing)
                enablement = directory / "enablement.json"
                if enablement.exists():
                    atomic_json(archive / "enablement.json", json.loads(enablement.read_text()))
                atomic_json(path, manifest)
            atomic_json(directory / "revision.json", dict(id=revision["id"], previous=previous,
                manifest_sha256=digest(manifest), introduced_at_round=trainer.round,
                created_at=time.time(), evaluation_only=revision["format"] != "jammed-probe-revision.v3"))
        trainer.evaluation_state = {}
    state = bind_probe_state(trainer, manifest, options, output, write=write)
    if changed and write:
        atomic_json(Path(output) / "probes/enablement.json", dict(**state,
            introduced_at_round=trainer.round, created_at=time.time(), evaluation_only=True))
    return changed
