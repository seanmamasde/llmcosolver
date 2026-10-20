"""Fixed, evaluation-only tree-search probes with explicit targets and budgets."""

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

from .api import SearchConfig
from .backends import ContextBudgetExceeded
from .search import search
from .supervised_sft import atomic_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def bind_probe_state(trainer, manifest, options, output, *, write=True):
    """Adding evaluation to an older checkpoint does not alter training identity."""
    expected = dict(format="fixed-search-probes.v1", manifest_sha256=digest(manifest),
                    interval=options.get("interval"), max_seconds=options["max_seconds"])
    if "time_fraction" in options:
        expected["time_fraction"] = options["time_fraction"]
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
    if not options or initial:
        return bool(options)
    if "time_fraction" in options:
        fraction = options["time_fraction"]
        return last is not None and spent >= last*(1-fraction)/fraction
    return completed_round % options["interval"] == 0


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


def run_local_probes(model, policy, manifest, make_env, *, rank=0, world=1, deadline=None):
    """Return compact results, never Examples, teachers, or optimizer updates."""
    config = SearchConfig(**manifest["search"])
    records = []
    external = getattr(policy, "external", False)
    with evaluation_context(model):
        try:
            if external:
                policy.begin_rollout(model)
            for case in manifest["cases"][rank::world]:
                row = dict(id=case["id"], cohort=case["cohort"], dimension=case["dimension"],
                           angle=case["angle"], root_bucket=case["root_bucket"],
                           target_size=case["target_size"], target_kind=case["target_kind"],
                           initial_size=case["initial_size"], seed=case["seed"], complete=False)
                if deadline is not None and time.time() >= deadline:
                    records.append({**row, "stop_reason": "not_started_deadline"})
                    continue
                env = make_env(case["root"])
                start = time.monotonic()
                before = dict(getattr(policy, "stats", {}))
                try:
                    result = search(env, policy, config, seed=case["seed"], deadline=deadline)
                except ContextBudgetExceeded:
                    records.append({**row, "stop_reason": "context_budget", "seconds": time.monotonic()-start})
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
                    "seconds": time.monotonic()-start})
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
        metrics.update({prefix+"policy_completed_round": completed_round,
                        prefix+"roots_planned_global": len(rows),
                        prefix+"roots_evaluated_global": sum(r["stop_reason"] != "not_started_deadline" for r in rows),
                        prefix+"roots_completed_global": len(done),
                        prefix+"complete_fraction": len(done)/len(rows),
                        prefix+"generated_tokens": sum(r.get("generated_tokens", 0) for r in rows),
                        prefix+"initial_ratio_mean": sum(r["initial_size"]/r["target_size"] for r in rows)/len(rows)})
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
    return metrics


def evaluate_fixed_probes(model, policy, manifest, make_env, options, output, completed_round, rank, world, cutoff):
    import torch.distributed as dist

    started = time.monotonic()
    deadline = min(cutoff, time.time()+options["max_seconds"])
    if dist.is_initialized():
        value = [deadline if rank == 0 else None]
        dist.broadcast_object_list(value, src=0)
        deadline = value[0]
    local = run_local_probes(model, policy, manifest, make_env, rank=rank, world=world, deadline=deadline)
    payload = dict(records=local, adapter_sha256=getattr(policy, "adapter_sha256", None), seconds=time.monotonic()-started)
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
    metrics["timing/search_probe_seconds"] = max(value["seconds"] for value in gathered)
    if rank == 0:
        slot = (completed_round//options.get("interval", 1)) % options.get("save_slots", 2)
        result = dict(format="fixed-search-probe-results.v1", manifest_sha256=digest(manifest),
                      policy_completed_round=completed_round, adapter_sha256=payload["adapter_sha256"],
                      evaluated_at=time.time(), metrics=metrics, results=records)
        atomic_json(Path(output) / "probes" / f"slot{slot}.json", result)
        atomic_json(Path(output) / "probes/latest.json", {k: v for k, v in result.items() if k != "results"})
    return metrics
