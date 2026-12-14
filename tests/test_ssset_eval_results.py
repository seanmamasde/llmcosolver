import json

import pytest

from llmcosolver.ssset.eval.results import checked, collect_runs, export, load_bank, merge_best, merge_stage, unmet
from llmcosolver.ssset.eval.refine import stage_plan


def test_organization_publication_opens_review(monkeypatch):
    import sys
    from types import SimpleNamespace
    from llmcosolver.ssset.eval.results import publish

    api = SimpleNamespace(upload_folder=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api, get_token=lambda: True))
    assert publish("results", "rl-bandit-lab/gemma4_ssset", "review")["create_pr"]
    assert not publish("results", "example/custom", "update")["create_pr"]


def test_max_size_union_never_regresses_and_rejects_invalid_sets():
    a, b = [1, 2, 4], [1, 3, 4]
    assert merge_best(4, [a], [b, a, [1]]) == [tuple(a), tuple(b)]
    assert merge_best(5, [a], [[1, 2, 4, 5]]) == [(1, 2, 4, 5)]
    assert merge_best(5, [[1, 2, 4, 5]], [a]) == [(1, 2, 4, 5)]
    for values in ([1, 2, 3], [1, 1], [1, 6], [True, 2], [1.0, 2.0]):
        with pytest.raises(ValueError):
            checked(5, values)


def test_verified_embedding_stays_on_the_optimal_plateau(tmp_path):
    pytest.importorskip("pyarrow")
    bank = {n: [(1, 2, 4)] for n in range(5, 10)}
    changes = merge_stage(bank, 5, [[1, 2, 4, 5]])
    assert [r["n"] for r in changes] == [5, 6, 7, 8]
    assert all(r["kind"] == "verified_embedding" for r in changes[1:])
    assert unmet(bank) == [9]
    export(bank, tmp_path, dict(generation=1, sources=[], stage_updates=[]))
    assert load_bank(tmp_path / "best_sets.json") == bank
    assert json.loads((tmp_path / "summary.json").read_text())["unmet"] == [9]


def test_partial_and_cpu_bridge_results_are_validated_and_merged(tmp_path):
    run = tmp_path / "run"
    (run / "partial").mkdir(parents=True)
    (run / "bridges").mkdir()
    (run / "manifest.json").write_text(json.dumps(dict(checkpoint=910, seconds_per_n=10800)))
    (run / "global_best_sets.json").write_text(json.dumps({"4": [[1, 2, 4]], "5": [[1, 2, 4]]}))
    (run / "partial/n_5.json").write_text(json.dumps(dict(n=5, sets=[[1, 2, 4, 5]], full_window_completed=False)))
    (run / "bridges/n_4.json").write_text(json.dumps(dict(n=4, sets=[[1, 3, 4]])))
    bank, sources = collect_runs([run], 4, 5)
    assert bank == {4: [(1, 2, 4), (1, 3, 4)], 5: [(1, 2, 4, 5)]}
    assert "partial" in sources[0]["record_kinds"]
    (run / "bridges/n_4.json").write_text(json.dumps(dict(n=4, sets=[[1.0, 2.0, 4.0]])))
    with pytest.raises(ValueError):
        collect_runs([run], 4, 5)


def test_each_goal_has_its_own_predecessor_then_target():
    plan = stage_plan([145, 194, 204, 209])
    assert [(s["n"], s["seed_n"]) for s in plan] == [
        (144, 143), (145, 144), (193, 192), (194, 193),
        (203, 202), (204, 203), (208, 207), (209, 208),
    ]


def test_independent_engines_have_distinct_compile_cache_namespaces(tmp_path, monkeypatch):
    import os
    from llmcosolver.ssset.eval.chain import configure_shard_caches

    keys = ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "VLLM_CACHE_ROOT")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    paths = set()
    for shard in range(8):
        configure_shard_caches(tmp_path, shard)
        for key in keys:
            path = os.environ[key]
            assert path not in paths
            paths.add(path)
    assert len(paths) == 24
