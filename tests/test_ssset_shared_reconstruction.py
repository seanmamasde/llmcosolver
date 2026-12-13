from llmcosolver.inspect_search_trace import inspect
from llmcosolver.ssset.block_search import Budget
from llmcosolver.ssset.shared_reconstruction import (
    environment_from_root,
    shared_from_set,
)
from llmcosolver.ssset.width_search import checked, width


def test_supplied_content_archive_and_single_primary_record(tmp_path):
    import json

    import pytest
    from llmcosolver.ssset.supplied import supplied_case

    f = tmp_path / "archive.json"
    f.write_text(json.dumps({"k": 4, "n": 100, "A": [-8, -7, -5, 2]}))
    assert supplied_case(f)["root"] == [-8, -7, -5, 2]
    stream = tmp_path / "primary.jsonl"
    row = (
        json.dumps({"parameters": {"n": 11}, "solution": [1, 2, 4, 11], "objective": 4})
        + "\n"
    )
    stream.write_text(row)
    assert supplied_case(stream)["root"] == [1, 2, 4, 11]
    stream.write_text(row + row)
    with pytest.raises(ValueError, match="single"):
        supplied_case(stream)


def test_native_tree_replays_compound_and_filters_budget_by_stable_letter(tmp_path):
    start = [-8, -7, -5, 2]
    cfg = Budget(windows=2, depth=3, expansions=9, credits=15, branch=3)
    result = shared_from_set(
        {"id": "physical-fixture", "root": start},
        cfg,
        mode="reconstruct",
        trace_dir=tmp_path,
    )
    assert result["shared_engine"] == "llmcosolver.search.TreeSearch"
    assert len(result["best"]) == len(start) and checked(result["best"]) == tuple(
        result["best"]
    )
    assert result["width"] < width(start) and result["primitive_edits"] <= 15
    assert result["screen_tapes"] and any(
        q["full_screen"].get("extension") for q in result["screen_tapes"]
    )
    replay = inspect(result["trace_archive"]["index"], environment_from_root)
    assert (
        replay["summary"]["solution"] == result["best"]
        and replay["primitive_edits"] == result["primitive_edits"]
    )
    assert replay["verified_scored_menus"] == 0


def test_native_reconstruction_keeps_supplied_witness_at_one_physical_edit(tmp_path):
    root = [-8, -7, -5, 2]
    run = shared_from_set(
        {"id": "one-edit", "root": root},
        Budget(credits=1),
        mode="edge_rebuild",
        trace_dir=tmp_path,
    )
    assert run["best"] == root and run["width_gain"] == 0
    assert 0 <= run["primitive_edits"] <= 1 and run["trace_archive"]["complete"]
