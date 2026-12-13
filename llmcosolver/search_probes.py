"""Fixed, evaluation-only tree-search probes with explicit targets and budgets."""

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import time
from uuid import uuid4

from .api import SearchConfig
from .backends import ContextBudgetExceeded
from .search import SEARCH_SEMANTICS, search
from .search_trace import capture_search, default_trace_directory, digest, private_directory, private_json
from .supervised_sft import atomic_json


def bind_probe_state(trainer, manifest, options, output, *, write=True):
    """Adding evaluation to an older checkpoint does not alter training identity."""
    expected = dict(format="fixed-search-probes.v1", manifest_sha256=digest(manifest),
                    interval=options.get("interval"), max_seconds=options["max_seconds"],
                    search_semantics=SEARCH_SEMANTICS)
    if options.get("per_root_seconds"):
        expected["per_root_seconds"] = options["per_root_seconds"]
    if "time_fraction" in options:
        expected["time_fraction"] = options["time_fraction"]
    for key in ("start_round","cohort_intervals"):
        if key in options:expected[key]=options[key]
    previous = getattr(trainer, "evaluation_state", {})
    if previous and previous != expected:
        raise ValueError("fixed probe identity or schedule changed across resume")
    if write:
        directory = Path(output) / "probes"
        path = directory / "manifest.json"
        if path.exists() and digest(json.loads(path.read_text())) != expected["manifest_sha256"]:
            raise ValueError("persisted fixed probe manifest differs")
        if not path.exists():
            atomic_json(path, manifest)
        if not (directory / "enablement.json").exists():
            atomic_json(directory / "enablement.json", dict(**expected, introduced_at_round=trainer.round,
                        created_at=time.time(), evaluation_only=True))
    trainer.evaluation_state = expected
    return expected


def probe_due(completed_round, options, *, initial=False, spent=0.0, last=None):
    """A fixed round interval, or a share of wall time: probe once training seconds
    since the previous probe reach last_probe_seconds * (1 - f) / f."""
    if options and "cohort_intervals" in options:
        return bool(due_cohorts(completed_round,options))
    if not options or initial:
        return bool(options)
    if "time_fraction" in options:
        fraction = options["time_fraction"]
        return last is not None and spent >= last*(1-fraction)/fraction
    return completed_round % options["interval"] == 0


def due_cohorts(completed_round,options):
    start=options.get("start_round",0)
    if type(start) is not int or start<0:raise ValueError("nonnegative probe start round required")
    intervals=options["cohort_intervals"]
    if not intervals or any(type(n) is not int or n<1 for n in intervals.values()):
        raise ValueError("positive per-cohort probe intervals required")
    return [cohort for cohort,interval in intervals.items()
            if completed_round>=start and (completed_round-start)%interval==0]


def scheduled_manifest(manifest,options,completed_round):
    if "cohort_intervals" not in options:return manifest
    cohorts=set(due_cohorts(completed_round,options))
    cycle=manifest.get("rotation_cycle",1)
    if type(cycle) is not int or cycle<1:raise ValueError("positive frontier rotation cycle required")
    slot=((completed_round-options.get("start_round",0))//options["interval"])%cycle
    cases=[c for c in manifest["cases"] if c["cohort"] in cohorts and c.get("rotation_slot") in (None,slot)]
    if not cases:raise ValueError("no probe cohort is due at this round")
    if len(cases)==len(manifest["cases"]):return manifest
    return {**manifest,"cases":cases,"parent_manifest_sha256":digest(manifest),
            **({"rotation_slot":slot} if "rotation_cycle" in manifest else {}),
            "unique_roots_per_cohort":{s:len({c.get("root_id",c["id"]) for c in cases if c["cohort"]==s})
                                       for s in sorted({c["cohort"] for c in cases})}}


@contextmanager
def evaluation_context(model):
    """Preserve learner mode and RNGs; the optimizer is never passed to probes."""
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    training = model.training
    device = next(model.parameters()).device
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []), torch.no_grad():
            model.eval()
            yield
    finally:
        model.train(training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def run_local_probes(model, policy, manifest, make_env, *, rank=0, world=1, deadline=None, per_root_seconds=None,
                     trace_directory=None, completed_round=None, breakthrough_directory=None):
    """Return compact results, never Examples, teachers, or optimizer updates."""
    configs={c["cohort"]:SearchConfig(**manifest.get("search_by_cohort",{}).get(c["cohort"],manifest["search"]))
             for c in manifest["cases"]}
    records = []
    external = getattr(policy, "external", False)
    factory = getattr(policy, "cfg", {}).get("environment_factory")
    if factory is None and hasattr(make_env, "__name__"):
        factory = f"{make_env.__module__}:{make_env.__name__}"
    with evaluation_context(model):
        try:
            if external:
                policy.begin_rollout(model)
            if trace_directory is not None and rank == 0:
                directory = Path(trace_directory)
                private_directory(directory)
                try:
                    (directory / "source").mkdir(mode=0o700)
                except FileExistsError:
                    # A direct retry can reuse the same directory, including another writer's live attempt.
                    directory = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
                    (directory / "source").mkdir(mode=0o700)
                trace_directory = directory
                export = getattr(policy, "export_path", None)
                if export is not None:
                    shutil.copytree(export, directory / "adapter")
                sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in Path(__file__).parent.glob("*.py")}
                for name in ("api.py", "search.py", "search_trace.py", "inspect_search_trace.py", "search_probes.py", "backends.py", "rollout_process.py", "supervised_sft.py", "learning.py", "training.py", "equiangular_jammed.py", "repair_planning.py", "geometry.py"):
                    destination = directory / "source" / name
                    destination.parent.mkdir(exist_ok=True)
                    shutil.copyfile(Path(__file__).with_name(name), destination)
                atomic_json(directory / "metadata.json", dict(format="fixed-search-probe-traces.v1",
                    search_semantics=SEARCH_SEMANTICS,
                    manifest=manifest, policy_completed_round=completed_round, world_size=world,
                    adapter_sha256=getattr(policy, "adapter_sha256", None), source_sha256=sources,
                    runtime_config=getattr(policy, "cfg", None),
                    created_at=time.time(), retention="all cases and rounds; no rotation",
                    timing=("search budgets only; no walltime cutoff" if deadline is None and per_root_seconds is None
                            else "walltime cap; capture overhead included")+"; compression after each search"))
            for case in manifest["cases"][rank::world]:
                config=configs[case["cohort"]]
                row = dict(id=case["id"], cohort=case["cohort"], dimension=case["dimension"],
                           angle=case["angle"], root_bucket=case["root_bucket"],
                           target_size=case["target_size"], target_kind=case["target_kind"],
                           initial_size=case["initial_size"], seed=case["seed"], complete=False)
                row.update({key: case[key] for key in ("global_lower", "global_upper", "global_optimum", "fixed_angle_upper") if key in case})
                row["protocol_sha256"]=digest(dict(case=case,search=manifest.get("search_by_cohort",{}).get(case["cohort"],manifest["search"]),
                                                   rollout=manifest.get("rollout")))
                row["call_budget"]=config.expansions
                if deadline is not None and time.time() >= deadline:
                    records.append({**row, "stop_reason": "not_started_deadline"})
                    continue
                env = make_env(case["root"])
                start = time.monotonic()
                before = dict(getattr(policy, "stats", {}))
                directory = trace_directory or breakthrough_directory or default_trace_directory()
                try:
                    with capture_search(directory, policy, case=case, rank=rank, world_size=world,
                                        completed_round=completed_round, retain_all=trace_directory is not None,
                                        filename=f"{case['id']}.jsonl.gz" if trace_directory else None,
                                        environment_factory=factory, per_root_seconds=per_root_seconds,
                                        probe_deadline=deadline, data_identity=manifest.get("data_identity")) as trace:
                        cutoff = min(deadline or float("inf"), time.time()+per_root_seconds) if per_root_seconds else deadline
                        try:
                            result = search(env, policy, config, seed=case["seed"], deadline=cutoff, trace=trace)
                        finally:
                            search_seconds = time.monotonic()-start
                except ContextBudgetExceeded:
                    records.append({**row, "stop_reason": "context_budget", "seconds": search_seconds, "trace": trace.archive})
                    continue
                summary = result.summary()
                best = summary["best_objective"]
                if best < case["initial_size"]:
                    raise ValueError("probe search lost its best-seen initial witness")
                synthetic_edges = 0
                node = result.best
                while node.parent is not None:
                    synthetic_edges += node.proposal.origin == "synthetic"
                    node = node.parent
                observed = [n for n in result.nodes if n.proposal and n.proposal.origin == "policy"]
                after = getattr(policy, "stats", {})
                records.append({**row, "complete": result.stop_reason != "walltime_budget",
                    "stop_reason": result.stop_reason, "best_size": best, "solution": result.solution,
                    "calls": result.calls, "nodes": len(result.nodes), "max_depth": summary["max_depth"],
                    "raw_proposals": result.raw_proposals, "duplicate_proposals": result.duplicate_proposals,
                    "policy_edges": len(observed), "invalid_policy_edges": sum(n.invalid for n in observed),
                    "best_path_synthetic_edges": synthetic_edges,
                    "generated_tokens": after.get("generated_tokens", 0)-before.get("generated_tokens", 0),
                    "seconds": search_seconds,
                    "best_size_by_calls":result.best_by_calls,
                    "planning_stats":result.planning_stats,
                    **({"trace": trace.archive} if trace.archive is not None else {})})
        finally:
            if external:
                policy.end_rollout()
    return records


def aggregate_probes(manifest, records, completed_round):
    expected = {c["id"] for c in manifest["cases"]}
    if len(records) != len(expected) or {r["id"] for r in records} != expected:
        raise ValueError("missing, duplicate, or unexpected distributed probe results")
    groups, metrics = defaultdict(list), {}
    for row in records:
        groups[row["cohort"]].append(row)
    for cohort, rows in groups.items():
        prefix = f"probe_{cohort}_fixed/"
        done = [r for r in rows if r["complete"]]
        attempted = [r for r in rows if "best_size" in r]
        metrics.update({prefix+"policy_completed_round": completed_round,
                        prefix+"roots_planned_global": len(rows),
                        prefix+"roots_evaluated_global": sum(r["stop_reason"] != "not_started_deadline" for r in rows),
                        prefix+"roots_completed_global": len(done),
                        prefix+"complete_fraction": len(done)/len(rows),
                        prefix+"generated_tokens": sum(r.get("generated_tokens", 0) for r in rows),
                        prefix+"initial_ratio_mean": sum(r["initial_size"]/r["target_size"] for r in rows)/len(rows)})
        if attempted:
            metrics[prefix+"anytime_best_seen_ratio_mean"] = sum(r["best_size"]/r["target_size"] for r in attempted)/len(attempted)
            metrics[prefix+"anytime_target_reached_fraction"] = sum(r["best_size"] >= r["target_size"] for r in attempted)/len(attempted)
            metrics[prefix+"anytime_target_hits"] = sum(r["best_size"] >= r["target_size"] for r in attempted)
            metrics[prefix+"global_lower_ratio_mean"] = sum(r["best_size"]/r["global_lower"] for r in attempted if r.get("global_lower"))/max(1, sum(bool(r.get("global_lower")) for r in attempted))
            metrics[prefix+"anytime_mean_gain"] = sum(r["best_size"]-r["initial_size"] for r in attempted)/len(attempted)
            lower_bound_cases = [r for r in attempted if r.get("global_lower")]
            if lower_bound_cases:
                metrics[prefix+"published_lower_bound_improvements"] = sum(r["best_size"] > r["global_lower"] for r in lower_bound_cases)
                metrics[prefix+"published_lower_bound_improvement_fraction"] = sum(r["best_size"] > r["global_lower"] for r in lower_bound_cases)/len(lower_bound_cases)
                metrics[prefix+"initial_published_lower_bound_improvements"] = sum(r["initial_size"]>r["global_lower"] for r in lower_bound_cases)
                metrics[prefix+"policy_new_lower_bound_improvements"] = sum(r["best_size"]>max(r["initial_size"],r["global_lower"]) for r in lower_bound_cases)
            jammed = [r for r in attempted if r.get("root_bucket") == "strict_jammed"]
            if jammed:
                metrics[prefix+"jammed_roots_evaluated"] = len(jammed)
                metrics[prefix+"jammed_improvement_fraction"] = sum(r["best_size"] > r["initial_size"] for r in jammed)/len(jammed)
            exact = [r for r in attempted if r.get("global_optimum")]
            if exact:
                metrics[prefix+"global_optimum_reached_fraction"] = sum(r["best_size"] >= r["global_optimum"] for r in exact)/len(exact)
                impossible = [r for r in exact if r.get("fixed_angle_upper") is not None
                              and r["fixed_angle_upper"] < r["global_optimum"]]
                metrics[prefix+"global_target_cases"] = len(exact)
                metrics[prefix+"global_target_impossible_at_fixed_angle"] = len(impossible)
                eligible = [r for r in exact if r.get("fixed_angle_upper") is not None
                            and r["fixed_angle_upper"] >= r["global_optimum"]]
                metrics[prefix+"global_target_not_ruled_out_cases"] = len(eligible)
                if eligible:
                    metrics[prefix+"global_hits_on_not_ruled_out_fraction"] = sum(
                        r["best_size"] >= r["global_optimum"] for r in eligible)/len(eligible)
        if not done:
            continue
        average = lambda fn: sum(fn(r) for r in done)/len(done)
        metrics.update({prefix+"best_seen_ratio_mean": average(lambda r: r["best_size"]/r["target_size"]),
                        prefix+"best_seen_gap_mean": average(lambda r: 1-r["best_size"]/r["target_size"]),
                        prefix+"target_reached_fraction": average(lambda r: r["best_size"] >= r["target_size"]),
                        prefix+"best_size_mean": average(lambda r: r["best_size"]),
                        prefix+"mean_gain": average(lambda r: r["best_size"]-r["initial_size"]),
                        prefix+"improved_root_fraction": average(lambda r: r["best_size"] > r["initial_size"]),
                        prefix+"target_gap_closed_mean": average(lambda r: (r["best_size"]-r["initial_size"])/(r["target_size"]-r["initial_size"])),
                         prefix+"search_calls_mean": average(lambda r: r["calls"])})
        planning=[r["planning_stats"] for r in done if r.get("planning_stats")]
        if planning:
            total=sum(sum(p["non_root_jam_actions"].values()) for p in planning)
            metrics[prefix+"non_root_jam_geometries_per_case"]=sum(p["non_root_jam_geometries"] for p in planning)/len(planning)
            metrics[prefix+"no_progress_return_edges_per_case"]=sum(p["no_progress_return_edges"] for p in planning)/len(planning)
            if total:
                metrics[prefix+"remove_fraction_at_non_root_jams"]=sum(p["non_root_jam_actions"].get("REMOVE",0) for p in planning)/total
                metrics[prefix+"stop_fraction_at_non_root_jams"]=sum(p["non_root_jam_actions"].get("STOP",0) for p in planning)/total
            best_total=sum(sum(p["incumbent_jam_actions"].values()) for p in planning)
            if best_total:
                metrics[prefix+"remove_fraction_at_incumbent_jams"]=sum(p["incumbent_jam_actions"].get("REMOVE",0) for p in planning)/best_total
                metrics[prefix+"stop_fraction_at_incumbent_jams"]=sum(p["incumbent_jam_actions"].get("STOP",0) for p in planning)/best_total
        improved = [r for r in done if r["best_size"] > r["initial_size"]]
        metrics[prefix+"improved_paths_with_synthetic_edge_fraction"] = (
            sum(r["best_path_synthetic_edges"] > 0 for r in improved)/len(improved) if improved else 0.0)
        proven = [r for r in done if r["target_kind"] == "proven_fixed_angle_optimum"]
        metrics[prefix+"proven_optimum_roots"] = len(proven)
        if proven:
            metrics[prefix+"proven_optimum_reached_fraction"] = sum(r["best_size"] >= r["target_size"] for r in proven)/len(proven)
        for dimension in sorted({r["dimension"] for r in done}):
            selected = [r for r in done if r["dimension"] == dimension]
            metrics[prefix+f"best_seen_ratio_d{dimension}"] = sum(r["best_size"]/r["target_size"] for r in selected)/len(selected)
            metrics[prefix+f"best_size_d{dimension}"] = max(r["best_size"] for r in selected)
            metrics[prefix+f"best_start_size_d{dimension}"] = max(r["initial_size"] for r in selected)
        prefixes=[r["best_size"] if r["calls"]<=1024 else r.get("best_size_by_calls",{}).get(1024,
                    r.get("best_size_by_calls",{}).get("1024")) for r in done]
        if all(v is not None for v in prefixes):
            metrics[prefix+"mean_gain_at_1024_calls"]=sum(v-r["initial_size"] for v,r in zip(prefixes,done,strict=True))/len(done)
            metrics[prefix+"published_lower_bound_improvements_at_1024_calls"]=sum(
                r.get("global_lower") is not None and v>r["global_lower"] for v,r in zip(prefixes,done,strict=True))
    return metrics


def evaluate_fixed_probes(model, policy, manifest, make_env, options, output, completed_round, rank, world, cutoff):
    import torch.distributed as dist

    started = time.monotonic()
    if options["max_seconds"] is None:
        if options.get("per_root_seconds") is not None:
            raise ValueError("budget-only probes cannot have a per-root time limit")
        deadline = None
    else:
        deadline = min(cutoff, time.time()+options["max_seconds"])
    attempt = f"{time.time_ns()}-{uuid4().hex}"
    if dist.is_initialized():
        value = [deadline if rank == 0 else None, attempt if rank == 0 else None]
        dist.broadcast_object_list(value, src=0)
        deadline, attempt = value
    traces = (Path(output) / "probes/traces" / f"round_{completed_round:06d}" / str(attempt)
              if options.get("retain_traces") else None)
    local = run_local_probes(model, policy, manifest, make_env, rank=rank, world=world, deadline=deadline,
                            per_root_seconds=options.get("per_root_seconds"), trace_directory=traces,
                            completed_round=completed_round, breakthrough_directory=Path(output) / "probes/breakthroughs")
    payload = dict(records=local, adapter_sha256=getattr(policy, "adapter_sha256", None), seconds=time.monotonic()-started)
    if traces is not None:
        atomic_json(traces/f"rank{rank}_results.json",payload)
    gathered = [None]*world
    if dist.is_initialized():
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]
    hashes = {v["adapter_sha256"] for v in gathered}
    if len(hashes) != 1:
        raise ValueError("probe ranks evaluated different policy weights")
    records = sorted([r for value in gathered for r in value["records"]], key=lambda r: r["id"])
    metrics = aggregate_probes(manifest, records, completed_round)
    if "rotation_slot" in manifest:metrics["probe_schedule/frontier_rotation_slot"]=manifest["rotation_slot"]
    metrics["timing/search_probe_seconds"] = max(value["seconds"] for value in gathered)
    if rank == 0:
        slot = (completed_round//options.get("interval", 1)) % options.get("save_slots", 2)
        result = dict(format="fixed-search-probe-results.v1", manifest_sha256=digest(manifest),
                      search_semantics=SEARCH_SEMANTICS,
                      policy_completed_round=completed_round, adapter_sha256=payload["adapter_sha256"],
                      evaluated_at=time.time(), metrics=metrics, results=records)
        private_json(Path(output) / "probes" / f"slot{slot}.json", result)
        private_json(Path(output) / "probes/latest.json", {k: v for k, v in result.items() if k != "results"})
        if traces is not None:
            private_json(traces / "results.json", result, replace=False)
    return metrics
