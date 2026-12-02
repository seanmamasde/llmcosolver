import gzip
import json
from dataclasses import asdict

from extremal import make_env
from llmcosolver import Proposal, RandomPolicy, SearchConfig, search
from llmcosolver.search_trace import SearchTrace


def test_trace_reconstructs_every_state_and_backup_without_changing_search(tmp_path):
    env = make_env(n=5, horizon=5)
    env.reset()
    config = SearchConfig(horizon=5, lookahead=2, children=8, expansions=60)
    plain = search(env, RandomPolicy(), config, seed=7)
    trace = SearchTrace(case={"id": "fixture", "root": {}}, completed_round=0)
    result = search(env, RandomPolicy(), config, seed=7, trace=trace)
    assert plain.trace() == result.trace() and plain.summary() == result.summary()
    path = tmp_path / "trace.jsonl.gz"
    trace.save(path)
    with gzip.open(path, "rt") as handle:
        events = [json.loads(line) for line in handle]
    nodes = {}
    for event in events:
        if event["event"] == "tree":
            for change in event["nodes"]:
                nodes.setdefault(change["id"], {}).update(change)
    assert len(nodes) == len(result.nodes)
    assert any(n["canonical"] is not None for n in nodes.values())
    for i, actual in enumerate(result.nodes):
        assert nodes[i]["state"] == json.loads(json.dumps(asdict(actual.env.state)))
        for key in ("credit", "own", "prefix", "continuation", "visits", "attempts", "advantage", "sample_count",
                    "local_calls", "training_credit", "comparison_calls", "advantage_ready"):
            assert nodes[i][key] == getattr(actual, key)
    assert events[-1]["summary"] == result.summary()
    assert sum(e["event"] == "selection" for e in events) == result.calls
    from llmcosolver.inspect_search_trace import inspect
    assert inspect(path, lambda row: env.clone())["complete_trace"]


def test_trace_keeps_duplicates_invalid_and_unselected_proposals():
    class Policy:
        def propose(self, env, count, seed):
            actions = [0, 0, 1, 2]
            return [Proposal(a, json.dumps(env.action_dict(a))) for a in actions] + [Proposal(None, "bad-json")]

    env = make_env(n=5, horizon=8)
    env.reset()
    trace = SearchTrace()
    search(env, Policy(), SearchConfig(children=1, expansions=1, force_kinds=()), trace=trace)
    raw = next(e for e in trace.events if e["event"] == "proposals")["proposals"]
    filtered = next(e for e in trace.events if e["event"] == "filter")
    assert len(raw) == 5 and raw[0] == raw[1] and raw[-1].text == "bad-json"
    assert len(filtered["fresh"]) == 4 and len(filtered["selected"]) == 1
    assert filtered["counts"][0] == dict(key=0, count=2)


def test_partial_trace_counts_only_completed_expansions(tmp_path):
    import pytest
    from llmcosolver.backends import ContextBudgetExceeded
    from llmcosolver.equiangular_repair import environment
    from llmcosolver.inspect_search_trace import inspect

    row = dict(parameters={"dimension": 3, "alpha": "1/3"},
               solution={"seidel": [[0]], "alpha": "1/3"}, horizon=8, remaining=8, max_points=8)
    class Policy:
        calls = 0
        def propose(self, env, count, seed):
            self.calls += 1
            if self.calls == 2:
                raise ContextBudgetExceeded("fixture")
            return RandomPolicy().propose(env, count, seed)

    trace = SearchTrace(case={"id": "partial", "root": row}, completed_round=0)
    with pytest.raises(ContextBudgetExceeded):
        search(environment(row), Policy(), SearchConfig(expansions=4), trace=trace)
    path = tmp_path / "partial.jsonl.gz"
    trace.save(path)
    assert inspect(path, environment)["complete_trace"] is False
