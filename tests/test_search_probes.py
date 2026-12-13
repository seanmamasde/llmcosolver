"""Fixed, split-aware search evaluation without optimizer or RNG side effects."""

import copy
from dataclasses import asdict
import json
from pathlib import Path
import random
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from llmcosolver.api import Proposal, SearchConfig
from llmcosolver.backends import ContextBudgetExceeded
from llmcosolver.equiangular_rl import fixed_probe_manifest
from llmcosolver.equiangular_sft import environment
from llmcosolver.learning import Example, LossConfig, update
from llmcosolver.search_probes import (
    aggregate_probes, bind_probe_state, digest, evaluate_fixed_probes, probe_due, run_local_probes,
)
from llmcosolver.training import Trainer


def row(d, n, target, *, geometry=None, remaining=17):
    matrix = [[0 if i == j else -1 for j in range(n)] for i in range(n)]
    return dict(parameters={"dimension": d, "alpha": f"1/{d}"},
                solution={"seidel": matrix, "alpha": f"1/{d}"}, horizon=192, remaining=remaining,
                max_points=8, source_size=target, source_geometry=geometry or f"simplex{d}",
                example_id=digest([d, n, target, remaining, geometry]))


def fixtures():
    rows = {"train": [row(2, n, 3) for n in (1, 2)],
            "validation": [row(3, n, 4) for n in (1, 2, 3)],
            "ood": [row(4, n, 5) for n in (1, 2, 3, 4)]}
    cfg = {"search": asdict(SearchConfig(horizon=8, lookahead=3, children=2, expansions=3,
                                        resamples=1, overgenerate=1, max_nodes=32, force_kinds=()))}
    options = dict(interval=10, seed=123, max_seconds=120, save_slots=2,
                   roots_per_split={"train": 2, "validation": 3, "ood": 4})
    return rows, cfg, options


class BaselineProbePolicy:
    external = True

    def __init__(self):
        self.begins = self.ends = 0

    def begin_rollout(self, model):
        self.model = model
        self.begins += 1
        assert not model.training and not torch.is_grad_enabled()

    def propose(self, env, count, seed):
        random.random()
        np.random.rand()
        torch.rand(1)
        actions = env.candidate_actions()
        action = next((a for a in actions if env.action_dict(a)["action"] == "ADD"), actions[0])
        return [Proposal(action, action, "baseline")]

    def end_rollout(self):
        self.ends += 1


def test_fixed_selection_is_order_independent_and_deduplicates_normalized_states():
    rows, cfg, options = fixtures()
    rows["train"] += [row(2, 1, 3, remaining=1), row(2, 3, 3)]  # Duplicate and already-solved root.
    original = copy.deepcopy(rows)
    manifest = fixed_probe_manifest(rows, cfg, options, {"source": "tiny"})
    for values in rows.values():
        values.reverse()
    assert fixed_probe_manifest(rows, cfg, options, {"source": "tiny"}) == manifest
    assert len(manifest["cases"]) == 9 and len({c["id"] for c in manifest["cases"]}) == 9
    for case in manifest["cases"]:
        assert case["root"]["remaining"] == case["root"]["horizon"] == 8
        assert case["initial_size"] < case["target_size"]
        assert case["target_kind"] == "proven_fixed_angle_optimum"
        assert "messages" not in case["root"] and "action" not in case["root"]
        env = environment(case["root"])
        assert env.problem.verify(env.best_solution())
    assert original["train"][0]["remaining"] == 17
    assert manifest["evaluation_only"]


def test_held_out_roots_exclude_training_states_and_full_training_geometries():
    rows, cfg, options = fixtures()
    rows["validation"] += [row(2, 1, 3, geometry="other-full-geometry"),
                            row(3, 2, 4, geometry="online-training-geometry")]
    manifest = fixed_probe_manifest(rows, cfg, options, {}, {"simplex2", "online-training-geometry"})
    selected = [c for c in manifest["cases"] if c["cohort"] == "validation"]
    assert len(selected) == 3
    assert {c["source_geometry"] for c in selected} == {"simplex3"}
    with pytest.raises(ValueError, match="not enough"):
        fixed_probe_manifest(rows, cfg, {**options, "roots_per_split": {"train": 100}}, {})


def test_witness_target_is_not_mislabelled_as_an_optimum():
    rows, cfg, options = fixtures()
    rows["train"] = [row(5, 2, 5)]  # A feasible5-line witness, but the upper bound is6.
    options = {**options, "roots_per_split": {"train": 1}}
    case = fixed_probe_manifest(rows, cfg, options, {})["cases"][0]
    assert case["target_size"] == 5 and case["fixed_angle_upper"] == 6
    assert case["target_kind"] == "verified_witness_size"


def test_probe_preserves_repair_incumbent_and_repeats_seeds():
    rows, cfg, options = fixtures()
    current = row(3, 1, 4)
    current.update(best_solution=row(3, 2, 4)["solution"], initial_size=2, pending=[])
    rows["train"] = [current]
    manifest = fixed_probe_manifest(rows, cfg, {**options, "roots_per_split": {"train": 1}, "repeats": 2}, {})
    assert len(manifest["cases"]) == 2
    a, b = manifest["cases"]
    assert a["root"] == b["root"] and a["seed"] != b["seed"]
    assert a["initial_size"] == 2 and a["root"]["best_solution"] == current["best_solution"]


def test_evaluation_preserves_training_state_rngs_and_partitions_ragged_roots():
    from test_learning import TinyLM

    rows, cfg, options = fixtures()
    manifest = fixed_probe_manifest(rows, cfg, options, {})
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters())
    update(model, optimizer, [Example((1,), (2,), imitation_weight=1)], LossConfig(kl=0))
    model.train()
    weights = copy.deepcopy(model.state_dict())
    adam = copy.deepcopy(optimizer.state_dict())
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    policy = BaselineProbePolicy()
    parts = [run_local_probes(model, policy, manifest, environment, rank=i, world=2) for i in range(2)]
    assert list(map(len, parts)) == [5, 4]
    records = sum(parts, [])
    metrics = aggregate_probes(manifest, records, 20)
    assert policy.begins == policy.ends == 2 and model.training
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in weights.items())
    assert all(torch.equal(v, optimizer.state_dict()["state"][k][name])
               for k, state in adam["state"].items() for name, v in state.items())
    assert random.getstate() == python_rng and torch.equal(torch_rng, torch.get_rng_state())
    actual_np = np.random.get_state()
    assert actual_np[0] == numpy_rng[0] and np.array_equal(actual_np[1], numpy_rng[1]) and actual_np[2:] == numpy_rng[2:]
    assert all(r["complete"] and r["calls"] <= 3 for r in records)
    for cohort in ("train", "validation", "ood"):
        selected = [r for r in records if r["cohort"] == cohort]
        assert metrics[f"probe_{cohort}_fixed/policy_completed_round"] == 20
        assert metrics[f"probe_{cohort}_fixed/best_seen_ratio_mean"] == pytest.approx(
            sum(r["best_size"]/r["target_size"] for r in selected)/len(selected))
        assert metrics[f"probe_{cohort}_fixed/complete_fraction"] == 1
    assert probe_due(20, options) and not probe_due(21, options)
    assert probe_due(21, options, initial=True)


def test_deadline_and_context_limits_are_reported_without_false_complete_scores():
    from test_learning import TinyLM

    rows, cfg, options = fixtures()
    manifest = fixed_probe_manifest(rows, cfg, options, {})
    policy = BaselineProbePolicy()
    records = run_local_probes(TinyLM(), policy, manifest, environment, deadline=time.time()-1)
    metrics = aggregate_probes(manifest, records, 0)
    assert metrics["probe_train_fixed/complete_fraction"] == 0
    assert "probe_train_fixed/best_seen_ratio_mean" not in metrics
    assert all(r["stop_reason"] == "not_started_deadline" for r in records)

    class TooLong(BaselineProbePolicy):
        def propose(self, env, count, seed):
            raise ContextBudgetExceeded("fixture state exceeds the context")

    policy = TooLong()
    records = run_local_probes(TinyLM(), policy, manifest, environment)
    assert policy.begins == policy.ends == 1
    assert all(not r["complete"] and r["stop_reason"] == "context_budget" for r in records)


def test_budget_only_probes_finish_every_case_despite_elapsed_walltime(tmp_path):
    import gzip
    from test_learning import TinyLM

    rows, cfg, options = fixtures()
    options.update(max_seconds=None, per_root_seconds=None, retain_traces=True)
    manifest = fixed_probe_manifest(rows, cfg, options, {})
    model, policy = TinyLM(), BaselineProbePolicy()
    evaluate_fixed_probes(model, policy, manifest, environment, options, tmp_path, 20, 0, 1, time.time()-1)
    attempt = next((tmp_path/"probes/traces/round_000020").iterdir())
    report = json.loads((attempt/"results.json").read_text())
    assert len(report["results"]) == len(manifest["cases"])
    assert all(r["complete"] and r["stop_reason"] in ("expansion_budget", "node_budget", "sampled_frontier_exhausted")
               for r in report["results"])
    assert any(r["calls"] == cfg["search"]["expansions"] for r in report["results"])
    for path in attempt.glob("*.jsonl.gz"):
        with gzip.open(path, "rt") as handle:
            events = [json.loads(line) for line in handle]
        assert next(e for e in events if e["event"] == "search_start")["deadline"] is None
        assert events[-1]["event"] == "search_end"
    assert policy.begins == policy.ends == 1
    with pytest.raises(ValueError, match="budget-only"):
        evaluate_fixed_probes(model, policy, manifest, environment, {**options,"per_root_seconds":1},
                              tmp_path, 20, 0, 1, time.time()+1)


def test_anytime_global_scores_include_partial_searches_without_calling_them_complete():
    manifest = {"cases": [{"id": "complete"}, {"id": "partial"}]}
    records = [dict(id=name, cohort="ood", dimension=3, target_size=4, initial_size=2,
                    global_lower=6, global_optimum=6, best_size=best, complete=complete,
                    stop_reason="expansion_budget" if complete else "walltime_budget",
                    calls=3, best_path_synthetic_edges=0, target_kind="verified_witness_size")
               for name, best, complete in (("complete", 4, True), ("partial", 3, False))]
    metrics = aggregate_probes(manifest, records, 2)
    assert metrics["probe_ood_fixed/complete_fraction"] == .5
    assert metrics["probe_ood_fixed/best_seen_ratio_mean"] == 1
    assert metrics["probe_ood_fixed/anytime_best_seen_ratio_mean"] == .875
    assert metrics["probe_ood_fixed/global_lower_ratio_mean"] == pytest.approx(7/12)
    assert metrics["probe_ood_fixed/global_optimum_reached_fraction"] == 0


def test_probe_reports_unreachable_global_targets_without_hiding_them():
    manifest = {"cases": [{"id": "possible"}, {"id": "impossible"}]}
    rows = [dict(id=name, cohort="validation", dimension=4, target_size=target,
                 initial_size=1, best_size=best, complete=False, stop_reason="walltime_budget",
                 global_optimum=6, global_lower=6, fixed_angle_upper=upper)
            for name,target,best,upper in (("possible",6,6,6),("impossible",4,4,4))]
    metrics = aggregate_probes(manifest, rows, 1)
    prefix = "probe_validation_fixed/"
    assert metrics[prefix+"global_optimum_reached_fraction"] == .5
    assert metrics[prefix+"anytime_target_reached_fraction"] == 1
    assert metrics[prefix+"global_target_impossible_at_fixed_angle"] == 1
    assert metrics[prefix+"global_target_not_ruled_out_cases"] == 1
    assert metrics[prefix+"global_hits_on_not_ruled_out_fraction"] == 1


def test_probe_identity_can_be_added_to_legacy_resume_without_changing_training(tmp_path):
    from test_learning import TinyLM

    rows, cfg, options = fixtures()
    manifest = fixed_probe_manifest(rows, cfg, options, {})
    model = TinyLM()
    trainer = Trainer(model, torch.optim.AdamW(model.parameters()), None, loss_config=LossConfig(kl=0))
    trainer.round, trainer.data_state = 17, {"training_split": "unchanged", "world_size": 8}
    before = copy.deepcopy(trainer.data_state)
    path = tmp_path / "legacy.pt"
    trainer.save(path)
    old = torch.load(path, weights_only=True)
    old.pop("evaluation_state")
    torch.save(old, path)
    trainer.load(path)
    assert trainer.evaluation_state == {}
    state = bind_probe_state(trainer, manifest, options, tmp_path)
    assert trainer.data_state == before and trainer.round == 17
    trainer.save(tmp_path / "new.pt")
    trainer.load(tmp_path / "new.pt")
    assert trainer.evaluation_state == state
    assert bind_probe_state(trainer, manifest, options, tmp_path) == state
    with pytest.raises(ValueError, match="identity"):
        bind_probe_state(trainer, {**manifest, "seed": 999}, options, tmp_path)
    with pytest.raises(ValueError, match="schedule"):
        bind_probe_state(trainer, manifest, {**options, "interval": 20}, tmp_path)


def distributed_probe_worker(rank, directory):
    import torch.distributed as dist
    from test_learning import TinyLM

    directory = Path(directory)
    dist.init_process_group("gloo", init_method="file://"+str(directory / "rendezvous"), rank=rank, world_size=2)
    try:
        rows, cfg, options = fixtures()
        manifest = fixed_probe_manifest(rows, cfg, options, {})
        result = evaluate_fixed_probes(TinyLM(), BaselineProbePolicy(), manifest, environment,
                                      options, directory, 20, rank, 2, time.time()+120)
        assert result["probe_ood_fixed/roots_completed_global"] == 4
        assert result["probe_validation_fixed/roots_completed_global"] == 3
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_real_two_rank_probe_reduction_and_bounded_result_export(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(distributed_probe_worker, args=(str(tmp_path),), nprocs=2, join=True)
    result = json.loads((tmp_path / "probes/slot0.json").read_text())
    assert result["policy_completed_round"] == 20 and len(result["results"]) == 9
    assert all(r["complete"] for r in result["results"])
    from llmcosolver.inspect_search_trace import inspect
    improved = [r for r in result["results"] if r["best_size"] > r["initial_size"]]
    assert improved
    for row in improved:
        tape = inspect(row["trace"]["index"], environment)
        assert tape["replayed_nodes"] == row["nodes"] and tape["summary"]["solution"] == row["solution"]


def test_direct_probe_retry_preserves_adapter_and_case_metadata(tmp_path):
    from test_learning import TinyLM

    rows, cfg, options = fixtures()
    manifest = fixed_probe_manifest(rows, cfg, {**options, "roots_per_split": {"train": 1}}, {})
    policy = BaselineProbePolicy()
    policy.export_path = tmp_path / "export"
    policy.export_path.mkdir()
    attempt = tmp_path / "probe"
    for step in (1, 2):
        policy.adapter_sha256 = f"revision-{step}"
        (policy.export_path / "identity").write_text(policy.adapter_sha256)
        result, = run_local_probes(TinyLM(), policy, manifest, environment, completed_round=step, trace_directory=attempt)
        saved = Path(result["trace"]["path"]).parent
        assert (saved / "adapter/identity").read_text() == policy.adapter_sha256
        assert json.loads((saved / "metadata.json").read_text())["policy_completed_round"] == step
    assert (attempt / "adapter/identity").read_text() == "revision-1"
    assert json.loads((attempt / "metadata.json").read_text())["policy_completed_round"] == 1


def test_full_probe_traces_keep_all_cases_and_repeated_round_attempts(tmp_path):
    import gzip
    from test_learning import TinyLM
    from llmcosolver.inspect_search_trace import inspect

    rows, cfg, options = fixtures()
    manifest = fixed_probe_manifest(rows, cfg, options, {})
    options["retain_traces"] = True
    assert fixed_probe_manifest(rows, cfg, options, {}) == manifest
    for _ in range(2):
        evaluate_fixed_probes(TinyLM(), BaselineProbePolicy(), manifest, environment,
                              options, tmp_path, 20, 0, 1, time.time()+120)
    attempts = list((tmp_path / "probes/traces/round_000020").iterdir())
    assert len(attempts) == 2
    for attempt in attempts:
        result = json.loads((attempt / "results.json").read_text())
        assert len(list(attempt.glob("*.jsonl.gz"))) == len(manifest["cases"])
        for row in result["results"]:
            with gzip.open(row["trace"]["path"], "rt") as handle:
                events = [json.loads(line) for line in handle]
            assert events[0]["case"]["id"] == row["id"]
            assert events[-1]["summary"]["best_objective"] == row["best_size"]
            assert events[-1]["summary"]["nodes"] == row["nodes"]
            verified = inspect(row["trace"]["path"], environment)
            assert verified["replayed_nodes"] == row["nodes"] and verified["complete_trace"]
