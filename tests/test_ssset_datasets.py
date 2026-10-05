import itertools
import json
from collections import Counter
from types import SimpleNamespace

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from extremal import get_problem
from llmcosolver.ssset.data.training import (
    EXCLUSION_SCHEMA, REPAIR_SCHEMA, expert_repairs, frontier_roots, generate,
    read_exclusions, read_witnesses, write_parquet,
)
from llmcosolver.ssset.domain.action import parse_action_json
from llmcosolver.ssset.domain.env import TreeEnvState, step_json
from llmcosolver.ssset.domain.prompt import build_messages
from llmcosolver.ssset.domain.sizes import get_optimal_size
from llmcosolver.ssset.domain.solver import Solver
from llmcosolver.ssset.train.repair import RepairReplay, shape_key


def small_witnesses():
    result = {}
    for n in range(1, 11):
        size = get_optimal_size(n)
        problem = get_problem("salem_spencer", n=n)
        result[n] = [list(values) for values in itertools.combinations(range(1, n+1), size)
                     if problem.verify(values)]
    return result


def write_grouped(path, witnesses):
    write_parquet(path, [dict(n=n, optimal_size=get_optimal_size(n),
                             solution_count=len(rows), solutions=rows)
                         for n, rows in witnesses.items()])


def test_public_and_legacy_witness_formats_preserve_root_order(tmp_path):
    witnesses = small_witnesses()
    # Intentionally reverse a group's order: ordering is part of seeded replay.
    witnesses[8].reverse()
    write_grouped(tmp_path / "grouped.parquet", witnesses)
    flat = [dict(n=n, elements=values) for n, rows in witnesses.items() for values in rows]
    write_parquet(tmp_path / "flat.parquet", flat)
    assert read_witnesses(tmp_path / "grouped.parquet") == witnesses
    assert read_witnesses(tmp_path / "flat.parquet") == witnesses
    roots = frontier_roots(witnesses, 5, 10)
    assert roots == frontier_roots(witnesses, 5, 10, workers=2)
    for n in range(5, 11):
        rows = [r for r in roots if r["n"] == n]
        k = max(k for k in range(1, n) if get_optimal_size(k) == get_optimal_size(n)-1)
        expected = [[x+t for x in w] for w in witnesses[k] for t in range(n-k+1)]
        assert [r["state"] for r in rows] == expected
        assert all(r["remaining_gap"] == 1 and r["source_k"] == k for r in rows)
        assert all(get_problem("salem_spencer", n=n).verify(r["state"]) for r in rows)
    assert {r["source_k"] for r in roots if r["n"] == 10} == {8}
    assert Counter(r["cls"] for r in roots)["frontier_jammed"] > 0
    with pytest.raises(ValueError, match="frontier k=8"):
        frontier_roots({4: witnesses[4]}, 9, 9)


@pytest.mark.parametrize("values", [[1, 1], [1, 3], [1.0, 2.0], [True, 2]])
def test_invalid_witnesses_are_not_silently_coerced(tmp_path, values):
    path = tmp_path / "bad.parquet"
    # Floats must remain floats in the source so the reader, not Arrow, rejects them.
    if any(isinstance(x, bool) for x in values):
        values = [True, False]
    write_parquet(path, [dict(n=2, elements=values)])
    with pytest.raises(ValueError):
        read_witnesses(path)


def test_repairs_replay_exclusions_and_parquet_sampling_match_jsonl(tmp_path):
    witnesses = small_witnesses()
    roots = frontier_roots(witnesses, 5, 10)
    root = next((i, r) for i, r in enumerate(roots)
                if r["n"] == 9 and r["cls"] == "frontier_jammed")
    index, row = root
    exclusions = [dict(n=9, state=row["state"], root_index=index, cohort="probe")]
    write_parquet(tmp_path / "exclude.parquet", exclusions, EXCLUSION_SCHEMA)
    assert read_exclusions(tmp_path / "exclude.parquet", roots) == exclusions
    rows, rejected = expert_repairs(roots, witnesses, exclusions, per_n=8)
    parallel, parallel_rejected = expert_repairs(roots, witnesses, exclusions, per_n=8, workers=2)
    assert rows == parallel and rejected == parallel_rejected and rows
    forbidden = shape_key(9, row["state"])
    for trajectory in rows:
        n, initial, target = trajectory["n"], trajectory["initial"], trajectory["target"]
        assert shape_key(n, initial) != forbidden
        assert trajectory["horizon"] == 192
        assert len(trajectory["moves"]) == len(set(initial) ^ set(target)) <= 40
        assert len(target) == get_optimal_size(n) == len(initial)+1
        state = TreeEnvState(Solver(n, initial), n, len(target), steps_remaining=192)
        for move in trajectory["moves"]:
            assert move["messages"] == build_messages(state.solver, turns_remaining=state.steps_remaining)
            assert move["state"] == state.solver.current
            assert move["remaining"] == state.steps_remaining
            outcome = step_json(state, parse_action_json(move["action"]))
            assert not outcome.invalid and not outcome.noop
            state = outcome.state
        assert state.solver.current == sorted(target)
    write_parquet(tmp_path / "repairs.parquet", rows, REPAIR_SCHEMA)
    (tmp_path / "repairs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    parquet, jsonl = RepairReplay(tmp_path / "repairs.parquet"), RepairReplay(tmp_path / "repairs.jsonl")
    assert parquet.trajectories == jsonl.trajectories
    assert parquet.sample_indices(64, 911, 0, length_cap=40) == jsonl.sample_indices(64, 911, 0, length_cap=40)
    exclusions[0]["root_index"] = 0
    write_parquet(tmp_path / "wrong.parquet", exclusions, EXCLUSION_SCHEMA)
    with pytest.raises(ValueError, match="index/state"):
        read_exclusions(tmp_path / "wrong.parquet", roots)


def test_offline_generation_runs_on_cpu_and_rejects_overwriting(tmp_path):
    source, excluded = tmp_path / "witnesses.parquet", tmp_path / "exclusions.json"
    write_grouped(source, small_witnesses())
    excluded.write_text('{"roots": []}')
    args = SimpleNamespace(
        witnesses=source, exclusions=excluded, out=tmp_path / "generated", workers=1,
        n_min=5, n_max=10, train_rules=12, val_rules=6, rule_seed=20260913,
        repair_seed=20260915, repairs_per_n=2, max_repair_length=40, horizon=192,
    )
    manifest = generate(args)
    assert manifest["rules"]["train"]["rows"] == 12
    assert manifest["rules"]["val"]["rows"] == 6
    assert manifest["repairs"]["trajectories"] > 0
    replay = RepairReplay(args.out / "repairs/train.parquet")
    assert sum(len(r["moves"]) for r in replay.trajectories) == manifest["repairs"]["actions"]
    assert len(pq.read_table(args.out / "roots/train.parquet")) == manifest["roots"]["rows"]
    assert pq.read_table(args.out / "repair_exclusions.parquet").schema == EXCLUSION_SCHEMA
    assert "source" not in manifest  # No host paths are embedded in the release.
    with pytest.raises(FileExistsError):
        generate(args)
