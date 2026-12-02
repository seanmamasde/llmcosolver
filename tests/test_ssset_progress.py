import gzip
import json

from llmcosolver.ssset.eval.progress import Reader, render, snapshot


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_run(root):
    stages = [dict(n=4, goal=5, role="predecessor"), dict(n=5, goal=5, role="target")]
    state = dict(status="stage_running", pid=123, jobid="fixture", identity={"checkpoint": 910},
                 current_stage=1, stages=stages, completed=[0], attempts={"0": 2, "1": 1},
                 generation=1, published_generation=1, updated_at=998)
    write(root / "state.json", state)
    write(root / "eval_results/baseline_summary.json", dict(
        instances=[dict(n=4, best_size=2, solution_count=1, known_optimal_size=3),
                   dict(n=5, best_size=3, solution_count=2, known_optimal_size=4)], unmet=[5]))
    write(root / "eval_results/best_sets.json", {"4": [[1, 2, 4]], "5": [[1, 2, 4], [1, 3, 4]]})
    write(root / "stages/00_goal5_n4/summary.json", {"targets": {"4": {"trees_run": 32}}})
    session = root / "stages/01_goal5_n5/sessions/attempt1"
    write(session / "launch.json", {"seed": 123})
    write(session / "windows/n_5.json", dict(start_epoch=900, end_epoch=1500, run=True))
    for shard, trees, updated in ((0, 4, 970), (1, 8, 980)):
        write(session / f"ready/shard{shard}.json", {"time": 899})
        write(session / f"shard{shard}/n_5/progress.json",
              dict(best_sets=[[1, 2, 4], [1, 2, 5]], trees_run=trees, batches=trees//4,
                   generated_tokens=100, updated_at=updated))
    live = session / "shard0/n_5/live_checkpoints/batch_000001/live.jsonl.gz"
    live.parent.mkdir(parents=True)
    with gzip.open(live, "wt") as handle:
        handle.write(json.dumps(dict(task=[{"index": 4}, 123], time=990,
            full_tree={"nodes": [dict(set=[1, 4, 5], invalid=False, noop=False),
                                 dict(set=[1, 2, 3, 4], invalid=True, noop=False),
                                 dict(set=[1, 2, 3, 4, 5], invalid=False, noop=True)]})) + "\n")
    return state, session, live


def test_counts_union_shards_archive_and_live_without_duplicate_inflation(tmp_path):
    fixture_run(tmp_path)
    result = snapshot(tmp_path, now=1000)
    prefix, target = result["rows"]
    assert (prefix["role"], prefix["status"], prefix["trees"]) == ("PREFIX", "DONE", 32)
    assert (target["baseline_size"], target["size"], target["target_size"]) == (3, 3, 4)
    assert (target["baseline_sets"], target["distinct_sets"], target["new_distinct_sets"]) == (2, 4, 2)
    assert target["trees"] == 12 and target["inflight_trees"] == 1
    assert result["active"]["tokens"] == 200
    assert result["active"]["oldest_age_seconds"] == 20
    assert result["live_unmet"] == [5]
    text = render(result)
    assert "Current: TARGET n=5" in text and "each PREFIX followed by its TARGET" in text
    assert result["roles"] == {"PREFIX": {"done": 1, "total": 1}, "TARGET": {"done": 0, "total": 1}}
    assert "3->3/4" in text and "(16.7%)" in text
    committed = snapshot(tmp_path, now=1000, include_live=False)
    assert committed["rows"][1]["distinct_sets"] == 3
    assert committed["active"]["inflight"] == 0


def test_larger_set_is_new_best_even_when_unique_count_decreases(tmp_path):
    _, session, _ = fixture_run(tmp_path)
    path = session / "shard0/n_5/progress.json"
    value = json.loads(path.read_text())
    reader = Reader()
    first = snapshot(tmp_path, reader=reader, now=1000)
    assert first["rows"][1]["size"] == 3
    value["best_sets"] = [[1, 2, 4, 5], [5, 4, 2, 1]]
    write(path, value)
    second = snapshot(tmp_path, reader=reader, now=1001)
    row = second["rows"][1]
    assert (row["size"], row["distinct_sets"], row["change"], row["new_distinct_sets"]) == (4, 1, "NEW BEST", 1)
    assert second["live_unmet"] == []
    assert "BEST 1" in render(second)


def test_only_current_attempt_failures_apply_and_finished_stage_is_not_active(tmp_path):
    state, session, _ = fixture_run(tmp_path)
    write(session.parent / "attempt0/failure_0.json", {"error": "old failure"})
    state["error"] = "historical startup failure"
    write(tmp_path / "state.json", state)
    assert snapshot(tmp_path, now=1000)["rows"][1]["status"] == "RUN"
    write(session / "failure_1.json", {"error": "current failure"})
    assert snapshot(tmp_path, now=1000)["rows"][1]["status"] == "ERROR"
    state.update(status="primary_plan_completed", completed=[0, 1])
    write(tmp_path / "state.json", state)
    write(tmp_path / "stages/01_goal5_n5/summary.json", {"targets": {"5": {"trees_run": 80}}})
    result = snapshot(tmp_path, now=1000)
    assert not result["active"] and result["completed_stages"] == 2
    assert result["rows"][1]["status"] == "DONE" and result["rows"][1]["trees"] == 80


def test_cached_viewer_follows_transition_to_the_next_prefix(tmp_path):
    state, _, _ = fixture_run(tmp_path)
    reader = Reader()
    assert snapshot(tmp_path, reader=reader, now=1000)["current_index"] == 1
    state["stages"] += [dict(n=8, goal=9, role="predecessor"), dict(n=9, goal=9, role="target")]
    state.update(current_stage=2, completed=[0, 1], updated_at=1998)
    state["attempts"]["2"] = 1
    write(tmp_path / "state.json", state)
    baseline = json.loads((tmp_path / "eval_results/baseline_summary.json").read_text())
    baseline["instances"] += [dict(n=8, best_size=3, solution_count=1, known_optimal_size=4),
                              dict(n=9, best_size=4, solution_count=1, known_optimal_size=5)]
    baseline["unmet"].append(9)
    write(tmp_path / "eval_results/baseline_summary.json", baseline)
    write(tmp_path / "eval_results/best_sets.json", {
        "4": [[1, 2, 4]], "5": [[1, 2, 4, 5]], "8": [[1, 2, 4]], "9": [[1, 2, 4, 5]],
    })
    session = tmp_path / "stages/02_goal9_n8/sessions/attempt1"
    write(session / "windows/n_8.json", dict(start_epoch=1900, end_epoch=2500, run=True))
    write(session / "shard0/n_8/progress.json", dict(
        best_sets=[[1, 2, 4, 5]], trees_run=4, batches=1, generated_tokens=99, updated_at=1990))
    value = snapshot(tmp_path, reader=reader, now=2000)
    assert value["current_index"] == 2 and value["active"]["trees"] == 4
    assert value["rows"][2]["role"] == "PREFIX" and value["rows"][2]["status"] == "RUN"
    assert value["rows"][2]["change"] == "NEW BEST"
    assert value["live_unmet"] == [9]
    assert "Current: PREFIX n=8" in render(value)
