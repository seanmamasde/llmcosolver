import json

from llmcosolver.ssset.eval.progress import render, snapshot


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_coverage_display_separates_pass_roots_from_witness_sets(tmp_path):
    put(tmp_path / "baseline_summary.json", {"instances": [
        {"n": 9, "best_size": 4, "solution_count": 1, "known_optimal_size": 5},
        {"n": 10, "best_size": 4, "solution_count": 1, "known_optimal_size": 5},
    ]})
    put(tmp_path / "eval_results/best_sets.json", {"9": [[1, 2, 4, 8]], "10": [[1, 2, 4, 8]]})
    stats = dict(n=9, roots_total=36, pass_id=2, target=5, hit=None,
                 counts={"pending": 24, "running": 4, "done": 6, "interrupted": 2},
                 total_claimed=48, total_completed=42, total_interrupted=2)
    state = dict(format="ssset-root-coverage-v1", status="running", pid=123, jobid="fixture",
                 session="sessions/attempt1", targets=[9, 10], current_n=9, phase_completed=[],
                 deadline=2000, search_deadline=1900, updated_at=995, generation=8, published_generation=8,
                 coverage={"9": stats, "10": None})
    put(tmp_path / "state.json", state)
    value = snapshot(tmp_path, now=1000)
    assert value["rows"][0]["unique_roots_ever"] == 36
    assert value["rows"][0]["claimed_this_pass"] == 12
    assert value["rows"][0]["distinct_sets"] == 1
    text = render(value)
    assert "Pass 2" in text and "6/36 completed" in text and "all-pass attempts 48" in text
    stats["hit"] = {"solution": [1, 2, 4, 8, 9], "source": {"kind": "search"}}
    put(tmp_path / "state.json", state)
    hit = snapshot(tmp_path, now=1001)
    assert hit["rows"][0]["status"] == "HANDOFF"
    assert hit["rows"][0]["size"] == 5
    assert "BEST 1" in render(hit)
    state.update(current_n=10, phase_completed=[9])
    put(tmp_path / "state.json", state)
    assert snapshot(tmp_path, now=1002)["rows"][0]["status"] == "SOLVED"


def test_four_gpu_single_target_continues_after_existing_hit(tmp_path):
    put(tmp_path / "baseline_summary.json", {"instances": [
        {"n": 9, "best_size": 5, "solution_count": 1, "known_optimal_size": 5},
    ]})
    put(tmp_path / "eval_results/best_sets.json", {"9": [[1, 2, 4, 8, 9]]})
    stats = dict(n=9, roots_total=36, pass_id=1, target=5,
                 hit={"solution": [1, 2, 4, 8, 9], "source": {"kind": "previous_run"}},
                 counts={"pending": 18, "running": 4, "done": 14, "interrupted": 0},
                 total_claimed=20, total_completed=14, total_interrupted=2, unique_roots_ever=20)
    state = dict(format="ssset-root-coverage-v1", status="running", pid=123, jobid="fixture",
                 session="sessions/attempt1", targets=[9], current_n=9, phase_completed=[],
                 shards=4, stop_after_first_hit=False, deadline=2000, search_deadline=1900,
                 updated_at=995, generation=8, published_generation=8, coverage={"9": stats})
    put(tmp_path / "state.json", state)
    for shard in range(4):
        put(tmp_path / f"sessions/attempt1/ready/shard{shard}.json", {"time": 999})
    value = snapshot(tmp_path, now=1000)
    assert value["rows"][0]["status"] == "RUN"
    assert value["rows"][0]["unique_roots_ever"] == 20
    text = render(value)
    assert "ready 4/4" in text and "continue collecting after optimum" in text
    assert "HANDOFF" not in text and "194 until" not in text
