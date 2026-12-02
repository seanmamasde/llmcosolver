import json

import pytest

from llmcosolver.ssset.eval.coverage import (
    advance_timed_phase, open_phase_window, prepare, prepare_phase, stops_on_hit, timed_durations,
)
from llmcosolver.ssset.eval.results import load_bank
from llmcosolver.ssset.eval.root_queue import RootQueue
from llmcosolver.ssset.eval.progress import render, snapshot
from llmcosolver.ssset.eval.results import atomic_json


def fixture_config(tmp_path):
    return dict(out=str(tmp_path), targets=[9, 10, 11], stage_seconds=[10, 20, None],
                deadline=360, shutdown_margin=60, shards=2, seed=27)


def test_timed_windows_keep_full_prefix_budgets_and_use_exact_allocation_tail(tmp_path):
    cfg = fixture_config(tmp_path)
    first = open_phase_window(cfg, 9, now=100)
    assert first["start_epoch"] == 102 and first["end_epoch"] == 112 and first["seconds"] == 10
    assert open_phase_window(cfg, 9, now=150) == first  # A resume cannot restart the clock.
    assert open_phase_window(cfg, 10, now=115)["seconds"] == 20
    last = open_phase_window(cfg, 11, now=140)
    assert last["start_epoch"] == 142 and last["end_epoch"] == 300
    assert last["policy"] == "remaining_allocation"
    assert not stops_on_hit(cfg, 9)
    short = {**cfg, "out": str(tmp_path / "short"), "deadline": 180}
    with pytest.raises(RuntimeError, match="not enough allocation"):
        open_phase_window(short, 9, now=100)


@pytest.mark.parametrize("changes", [
    {"stage_seconds": [10, None, 20]}, {"stage_seconds": [10, -1, None]},
    {"stage_seconds": [10, float("inf"), None]}, {"stage_seconds": [10, None]},
    {"targets": [9, 11, 12]},
])
def test_invalid_timed_plans_are_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        timed_durations({**fixture_config(tmp_path), **changes})


def test_timed_handoff_waits_for_all_shards_and_merges_before_seeding_next_n(tmp_path):
    cfg = fixture_config(tmp_path)
    bank = {8: [(1, 2, 4, 8)], 9: [(1, 2, 4, 8, 9)], 10: [(1, 2, 4, 8, 9)], 11: [(1, 2, 4, 8, 9)]}
    queue = RootQueue(tmp_path / "queue.sqlite")
    prepare_phase(cfg, 9, bank, queue)
    assert queue.hit(9) is not None  # Existing optimum must not shorten the fixed window.
    state = dict(current_n=9, phase_completed=[], windows={})
    session = tmp_path / "session"
    merged = []

    def ingest():
        merged.append(state["current_n"])
        if state["current_n"] == 9:
            bank[9].append((1, 2, 6, 8, 9))

    assert not advance_timed_phase(cfg, state, session, bank, queue, ingest, now=100)
    atomic_json(session / "ready/shard0.json", {})
    assert not advance_timed_phase(cfg, state, session, bank, queue, ingest, now=100)
    atomic_json(session / "ready/shard1.json", {})
    assert advance_timed_phase(cfg, state, session, bank, queue, ingest, now=100)
    assert state["windows"]["9"]["start_epoch"] == 102 and merged == []
    atomic_json(session / "shard0/n_9/done.json", {})
    assert not advance_timed_phase(cfg, state, session, bank, queue, ingest, now=112)
    atomic_json(session / "shard1/n_9/done.json", {})
    assert not advance_timed_phase(cfg, state, session, bank, queue, ingest, now=110)
    assert advance_timed_phase(cfg, state, session, bank, queue, ingest, now=112)
    assert merged == [9] and state["current_n"] == 10 and state["phase_completed"] == [9]
    next_pool = json.loads((tmp_path / "pools/n_10.json").read_text())
    assert next_pool["source_sets"] == 2
    assert state["windows"]["10"]["end_epoch"] == 134
    for shard in range(2):
        atomic_json(session / f"shard{shard}/n_10/done.json", {})
    assert advance_timed_phase(cfg, state, session, bank, queue, ingest, now=134)
    assert state["current_n"] == 11 and state["windows"]["11"]["end_epoch"] == 300
    for shard in range(2):
        atomic_json(session / f"shard{shard}/n_11/done.json", {})
    assert advance_timed_phase(cfg, state, session, bank, queue, ingest, now=300)
    assert state["phase_completed"] == [9, 10, 11] and merged == [9, 10, 11]
    assert not advance_timed_phase(cfg, state, session, bank, queue, ingest, now=301)
    queue.close()


def test_watcher_displays_three_timed_stages_and_existing_optimum_as_running(tmp_path):
    atomic_json(tmp_path / "baseline_summary.json", {"instances": [
        {"n": n, "best_size": 5, "solution_count": 1, "known_optimal_size": 5} for n in (9, 10, 11)]})
    atomic_json(tmp_path / "eval_results/best_sets.json", {str(n): [[1, 2, 4, 8, 9]] for n in (9, 10, 11)})
    stats = dict(n=9, roots_total=20, pass_id=1, target=5, hit={"solution": [1, 2, 4, 8, 9]},
                 counts=dict(pending=12, running=8, done=0, interrupted=0),
                 total_claimed=8, total_completed=0, total_interrupted=0)
    state = dict(format="ssset-timed-coverage-v1", status="running", pid=1, jobid="fixture", session="session",
                 targets=[9, 10, 11], current_n=9, phase_completed=[], shards=2, stop_after_first_hit=False,
                 stage_seconds=[18000, 18000, None], deadline=80000, search_deadline=79400, updated_at=1099,
                 generation=1, published_generation=1, coverage={"9": stats, "10": None, "11": None},
                 windows={"9": dict(start_epoch=1000, end_epoch=19000)})
    atomic_json(tmp_path / "state.json", state)
    for shard in range(2):
        atomic_json(tmp_path / f"session/ready/shard{shard}.json", {})
    value = snapshot(tmp_path, now=1100)
    assert [r["status"] for r in value["rows"]] == ["RUN", "WAIT", "WAIT"]
    text = render(value)
    assert "seed n=8 -> 9 (05:00:00) -> 10 (05:00:00) -> 11 (remaining allocation)" in text
    assert "Window 00:01:40/05:00:00" in text and "succeeds" not in text
    state.update(current_n=10, phase_completed=[9])
    atomic_json(tmp_path / "state.json", state)
    assert snapshot(tmp_path, now=19001)["rows"][0]["status"] == "DONE"


def test_jump_stages_start_only_from_external_seeds_with_record_targets(tmp_path):
    atomic_json(tmp_path / "source/eval_results/best_sets.json", {"9": [[1, 2, 4, 8, 9]]})
    atomic_json(tmp_path / "source/eval_results/summary.json", {"generation": 0, "sources": []})
    seeds = tmp_path / "seeds.json"
    atomic_json(seeds, {"pools": {
        "14": dict(target_size=8, source_n=13, sets=[[1, 2, 4, 5, 10, 11, 13]], record={}),
        "20": dict(target_size=9, source_n=14, sets=[[1, 2, 4, 5, 10, 11, 13, 14]], record={})}})
    cfg = dict(out=str(tmp_path / "run"), source_run=str(tmp_path / "source"), run_id="jumps",
               targets=[14, 20], stage_seconds=[10, None], seed_file=str(seeds), seed=5, shards=1)
    with pytest.raises(ValueError):
        timed_durations({k: v for k, v in cfg.items() if k != "seed_file"})
    prepare(cfg)
    run = tmp_path / "run"
    bank = load_bank(run / "eval_results/best_sets.json")
    assert bank[14] == [(1, 2, 4, 5, 10, 11, 13)] and bank[20] == [(1, 2, 4, 5, 10, 11, 13, 14)]
    pool = json.loads((run / "pools/n_14.json").read_text())
    assert pool["target_size"] == 8 and pool["seed_policy"] == "external_records_v1"
    queue = RootQueue(run / "queue.sqlite")
    # Greedy completion of the 13-set is recorded as augmentation, never as search.
    assert queue.hit(14)["source"] == {"kind": "seed_augmentation"}
    prepare_phase(cfg, 20, bank, queue)
    assert queue.stats(20)["target"] == 9
    assert json.loads((run / "pools/n_20.json").read_text())["source_n"] == 14
    queue.close()
    state = dict(format="ssset-timed-coverage-v1", status="running", pid=1, jobid="fixture", session="session",
                 identity=dict(seed_file=str(seeds)), targets=[14, 20], current_n=14, phase_completed=[],
                 shards=1, stage_seconds=[10, None], deadline=500, search_deadline=440, updated_at=100,
                 generation=0, published_generation=0, coverage={"14": None, "20": None}, windows={})
    atomic_json(run / "state.json", state)
    text = render(snapshot(run, now=100))
    assert "seed external records -> 14" in text and "20 WAIT     8->8/9" in text


def test_all_ten_windows_including_204_are_fixed_at_280_minutes(tmp_path):
    cfg = dict(out=str(tmp_path), targets=list(range(195, 205)), stage_seconds=[16800]*10,
               deadline=200000, shutdown_margin=600)
    now = 100
    for n in cfg["targets"]:
        window = open_phase_window(cfg, n, now=now)
        assert window["seconds"] == 16800 and window["policy"] == "fixed_duration"
        now = window["end_epoch"]+3
    assert now < cfg["deadline"]-cfg["shutdown_margin"]


def test_predecessor_pool_uses_only_the_previous_interval(tmp_path):
    from llmcosolver.ssset.eval.chain import augment

    bank = {8: [(1, 2, 4, 8)], 9: [(2, 5, 9)]}
    cfg = fixture_config(tmp_path)
    queue = RootQueue(tmp_path / "queue.sqlite")
    try:
        prepare_phase(cfg, 9, bank, queue)
        data = json.loads((tmp_path / "pools/n_9.json").read_text())
        assert data["source_n"] == 8
        assert {tuple(row) for row in data["sets"]} == {tuple(row) for row in augment(9, bank[8])}
    finally:
        queue.close()


def test_unsupported_seed_policy_cannot_resume(tmp_path):
    atomic_json(tmp_path / "pools/n_9.json", {"seed_policy": "unsupported"})
    with pytest.raises(ValueError, match="unsupported seed policy"):
        prepare_phase(fixture_config(tmp_path), 9, {}, None)
