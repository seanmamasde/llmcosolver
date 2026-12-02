import json
import time

import pytest

from extremal import ConstructionEnv, Pool, get_problem, make_env
from extremal.constructions import equiangular, kissing
from llmcosolver import Proposal, RandomPolicy, SearchConfig, search


@pytest.mark.parametrize("kind", ["salem", "kissing", "lines", "seidel"])
def test_same_search_api_on_all_environments(kind):
    if kind == "salem":
        env = make_env(n=9, horizon=20)
    elif kind == "seidel":
        env = make_env(
            "equiangular_lines",
            mode="seidel",
            dimension=2,
            alpha="1/2",
            max_lines=4,
            horizon=20,
        )
    else:
        p, w = kissing(3) if kind == "kissing" else equiangular(6, coordinates=True)
        if kind == "lines":
            p = get_problem("equiangular_lines", dimension=4, alpha="1/3")
        env = ConstructionEnv(Pool(p, w), horizon=20)
    env.reset(seed=17)
    original = env.key()
    config = SearchConfig(
        horizon=12, lookahead=4, children=3, expansions=24, resamples=2, max_nodes=128
    )
    result = search(env, RandomPolicy(), config, seed=17)
    assert env.key() == original
    assert (
        result.calls <= 24
        and len(result.nodes) <= 128
        and max(n.depth for n in result.nodes) <= 12
    )
    assert all(n.attempts <= 2 for n in result.nodes)
    problem = env.problem if kind == "seidel" else env.domain.problem
    assert problem.verify(result.solution)
    assert result.summary() == search(env, RandomPolicy(), config, seed=17).summary()


def test_invalid_policy_cannot_pollute_best_witness_and_synthetic_has_no_logprob():
    class BadPolicy:
        def propose(self, env, count, seed):
            return [Proposal(None, "invalid-json")] * count

    env = make_env(n=9, horizon=12)
    env.reset(options={"selected": [0, 1, 3]})
    result = search(
        env,
        BadPolicy(),
        SearchConfig(horizon=12, lookahead=5, expansions=16, children=2),
    )
    assert env.domain.problem.verify(result.solution) and len(result.solution) >= 3
    assert any(n.proposal and n.proposal.origin == "synthetic" for n in result.nodes)
    assert all(
        not n.proposal.old_logprobs
        for n in result.nodes
        if n.proposal and n.proposal.origin == "synthetic"
    )
    assert all(n.credit < 0 for n in result.nodes if n.invalid)


def test_deadline_and_node_budget_are_real():
    env = make_env(n=9)
    env.reset()
    result = search(env, RandomPolicy(), deadline=time.time() - 1)
    assert result.calls == 0 and result.stop_reason == "walltime_budget"
    result = search(env, RandomPolicy(), SearchConfig(max_nodes=2, expansions=10))
    assert len(result.nodes) == 2 and result.stop_reason == "node_budget"
    assert result.root.env.state.remaining == 192


def test_transpositions_preserve_local_arrivals_and_shared_continuation():
    env = make_env(n=5, horizon=5)
    env.reset()
    result = search(
        env,
        RandomPolicy(),
        SearchConfig(horizon=5, lookahead=2, children=8, expansions=60),
        seed=7,
    )
    aliases = [n for n in result.nodes if n.canonical is not None]
    assert aliases
    for node in aliases:
        assert node is not node.canonical and node.parent is not None
        assert node.env.key() == node.canonical.env.key()
        assert node.continuation == node.canonical.continuation
        assert node.credit == max(node.prefix, node.continuation)


def test_terminal_root_never_requests_a_policy_call():
    env = make_env(n=1, horizon=1)
    env.reset()
    env.step(0)
    result = search(env, RandomPolicy())
    assert result.calls == 0 and result.solution == [1]


def test_sampling_frequency_guides_the_next_expansion():
    class Policy:
        def __init__(self, preferred):
            self.preferred, self.selections = preferred, []

        def propose(self, env, count, seed):
            self.selections.append(env.state.selected)
            actions = [0, 1] + [self.preferred]*(count-2)
            return [Proposal(a, json.dumps(env.action_dict(a)), "policy") for a in actions]

    env = make_env(n=5, horizon=8)
    env.reset()
    for preferred in (0, 1):
        policy = Policy(preferred)
        result = search(env, policy, SearchConfig(horizon=8, expansions=2, children=2,
                        overgenerate=4, force_kinds=(), policy_prior=True))
        assert policy.selections[1] == (preferred,)
        chosen = next(c for c in result.root.children if c.proposal.action == preferred)
        assert chosen.sample_count == 7


def test_free_decision_transpositions_have_dependency_ordered_backup():
    env = make_env("equiangular_lines", mode="sign", dimension=7, alpha="1/3", horizon=12)
    env.reset()
    result = search(env, RandomPolicy(), SearchConfig(horizon=12, lookahead=5, expansions=180,
                    children=4, policy_prior=True, force_kinds=("ADD", "REMOVE")), seed=7)
    for node in result.nodes:
        if node.canonical:
            assert node.continuation == node.canonical.continuation
        else:
            assert node.continuation == max([node.own, *[c.continuation for c in node.children]])
