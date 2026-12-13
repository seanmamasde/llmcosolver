import gzip
import json
from dataclasses import asdict

import pytest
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


@pytest.mark.parametrize('version', [5, 6])
def test_geometry_replay_binds_child_proposal_on_creation_and_update(monkeypatch, version):
    from copy import deepcopy
    import llmcosolver.inspect_search_trace as replay
    from llmcosolver.cli import environment_from_root
    from llmcosolver.geometry_repair import proposal_order, scored_menu

    spec = dict(schema='extremal.pool.v1', problem='kissing_number', parameters=dict(dimension=2),
                selected=[0, 1], items=[[1, 0], [-1, 0], [10, 1], [4, 5], [4, -5]])
    root = dict(mode='repair', pool_spec=spec, repair_version=version, seed=27, horizon=3)
    trace = SearchTrace(case={'id': 'fixture', 'root': root}, completed_round=0,
                        decoder='geometry-menu-v1', adapter_sha256='fixture', context=32)

    class Ranked:
        def propose(self, env, count, seed):
            prompt, actions, reserved = scored_menu(env, seed)
            scores = [{6: 2, 10: 1, 5: 0}[a] for a in actions]
            order = proposal_order(env, actions, scores, count, reserved)
            trace('geometry_menu', prompt=prompt, actions=actions, order=order, logits=scores,
                  prompt_ids=[9], letter_ids=[11, 12, 13], adapter_sha256='fixture')
            return [Proposal(actions[i], json.dumps(env.action_dict(actions[i])), 'policy',
                             (9,), (11 + i,)) for i in order]

    cfg = SearchConfig(horizon=3, children=2, expansions=1, force_kinds=(), overgenerate=1)
    search(environment_from_root(root), Ranked(), cfg, trace=trace)
    events = replay.normalized(trace.events)
    monkeypatch.setattr(replay, 'records', lambda path: iter(events))
    snapshots = [e['nodes'] for e in events if e['event'] == 'tree']
    proposal = snapshots[1][-1]['proposal']
    assert proposal['action'] == (5 if version == 5 else 10)
    snapshots[-1].append(dict(id=2, proposal=deepcopy(proposal)))
    assert replay.inspect('memory', environment_from_root)['complete_trace']
    for node in (snapshots[1][-1], snapshots[-1][-1]):
        original = node['proposal']
        for field, value in [('token_ids', snapshots[1][-2]['proposal']['token_ids']),
                             ('prompt_ids', [8]), ('origin', 'synthetic'), ('old_logprobs', [0]),
                             ('text', original['text'] + ' '), ('actor', 'other')]:
            node['proposal'] = dict(original, **{field: value})
            with pytest.raises(AssertionError, match='geometry proposal mismatch'):
                replay.inspect('memory', environment_from_root)
        node['proposal'] = original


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
