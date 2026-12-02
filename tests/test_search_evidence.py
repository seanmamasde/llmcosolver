"""Regression fixtures for free decisions and unequal continuation search effort."""

from dataclasses import dataclass, replace
import json

from llmcosolver import Proposal, SearchConfig, search
from llmcosolver.learning import examples_from_tree
from llmcosolver.search import Node, assign_advantages
from llmcosolver.search_trace import SearchTrace


@dataclass(frozen=True)
class State:
    branch: int = -1
    depth: int = 0
    remaining: int = 10
    terminated: bool = False


class FreeDecisions:
    """Both alternatives reach the same reward after three free decisions."""
    action_exhaustive = True

    def __init__(self, state=State()):
        self.state = state

    def clone(self):
        return FreeDecisions(self.state)

    def limit_budget(self, turns):
        self.state = replace(self.state, remaining=min(turns, self.state.remaining))

    def key(self):
        return self.state

    def candidate_actions(self):
        return [] if self.state.terminated else [0, 1] if self.state.branch < 0 else [0]

    def action_dict(self, action):
        return {"action": "ADVANCE", "id": action}

    def parse_action(self, text):
        return json.loads(text)["id"]

    def info(self):
        return dict(objective=3 if self.state.terminated else 0,
                    best_objective=3 if self.state.terminated else 0)

    def best_solution(self):
        return [self.state.branch] if self.state.terminated else []

    def step(self, action):
        assert action in self.candidate_actions()
        depth = self.state.depth+1
        done = depth == 4
        self.state = State(action if self.state.branch < 0 else self.state.branch,
                           depth, self.state.remaining-int(done), done)
        return None, 3.0 if done else 0.0, done, False, dict(**self.info(), invalid_action=False)


class MajorityPolicy:
    def propose(self, env, count, seed):
        actions = ([0]*(count-1)+[1]) if env.state.branch < 0 else [0]*count
        return [Proposal(a, json.dumps(env.action_dict(a)), "policy", (1,), (2+a,), (-.5,)) for a in actions]


def test_free_decision_focus_yields_and_equal_returns_do_not_invent_preference():
    trace = SearchTrace()
    cfg = SearchConfig(horizon=10, lookahead=2, expansions=10, children=2, overgenerate=4,
                       resamples=1, force_kinds=(), policy_prior=True)
    result = search(FreeDecisions(), MajorityPolicy(), cfg, trace=trace)
    plus, minus = result.root.children
    assert plus.sample_count == 7 and minus.sample_count == 1
    assert plus.local_calls == minus.local_calls == 3
    assert plus.training_credit == minus.training_credit and plus.training_credit > 3
    assert plus.advantage == minus.advantage == 0
    assert all(n.advantage_ready for n in (plus, minus))
    calls = [e for e in trace.events if e["event"] == "selection"]
    assert all(e["call"] < e["focus_call_limit"] for e in calls)
    frontier_switch = next(e for e in calls if e["call"] == 2)
    assert frontier_switch["node"] != frontier_switch["previous_focus"]
    assert minus.attempts > 0


def test_budget_cutoff_leaves_unsearched_sibling_unknown_and_out_of_ppo():
    result = search(FreeDecisions(), MajorityPolicy(), SearchConfig(horizon=10, lookahead=4,
                    expansions=4, children=2, overgenerate=4, force_kinds=(), policy_prior=True))
    plus, minus = result.root.children
    assert plus.credit > minus.credit and plus.local_calls == 3 and minus.local_calls == 0
    assert not plus.advantage_ready and not minus.advantage_ready
    assert plus.training_credit is minus.training_credit is None
    assert plus.advantage == minus.advantage == 0
    assert examples_from_tree(result) == []


def test_unequal_effort_uses_earlier_return_and_ignores_borrowed_canonical_value():
    root = Node(None)
    observed = Proposal(0, '{"id":0}', "policy")
    a = Node(None, parent=root, proposal=observed, local_calls=100,
             credit=10, return_history=[(0, 0), (2, 3), (80, 10)])
    b = Node(None, parent=root, proposal=observed, local_calls=2,
             credit=3, return_history=[(0, 0), (2, 3)])
    root.children = [a, b]
    assign_advantages([root, a, b])
    assert a.comparison_calls == b.comparison_calls == 2
    assert a.training_credit == b.training_credit == 3
    assert a.advantage == b.advantage == 0
    alias = Node(None, parent=root, proposal=observed, canonical=a, credit=10, return_history=[(0, 0)])
    root.children = [b, alias]
    b.training_credit, b.comparison_calls, b.advantage_ready = None, None, False
    assign_advantages([root, b, alias])
    assert not b.advantage_ready and not alias.advantage_ready


def test_terminal_outcome_is_known_without_a_continuation_call():
    root = Node(None)
    action = Proposal(0, '{"id":0}', "policy")
    good = Node(None, parent=root, proposal=action, local_calls=3, return_history=[(0, 0), (3, 4)])
    bad = Node(None, parent=root, proposal=action, invalid=True, terminal=True, return_history=[(0, -1)])
    root.children = [good, bad]
    assign_advantages([root, good, bad])
    assert good.advantage > 0 and bad.advantage < 0
    assert good.comparison_calls == bad.comparison_calls == 3


def test_equal_compute_can_learn_real_differences_and_synthetic_unknown_stays_masked():
    root = Node(None)
    action = Proposal(0, '{"id":0}', "policy", (1,), (2,), (-.5,))
    good = Node(None, parent=root, proposal=action, local_calls=5, return_history=[(0, 0), (2, 4)])
    bad = Node(None, parent=root, proposal=action, local_calls=2, return_history=[(0, 0), (2, 1)])
    fallback = Node(None, parent=root, proposal=Proposal(1, '{"id":1}', "synthetic"),
                    credit=10, return_history=[(0, 0)])
    root.children = [good, bad, fallback]
    assign_advantages([root, good, bad, fallback])
    assert good.advantage > 0 > bad.advantage
    assert fallback.imitation_weight == 0 and fallback.training_credit is None
    fallback.local_calls = 2
    fallback.return_history.append((2, 5))
    assign_advantages([root, good, bad, fallback])
    assert fallback.imitation_weight == 1 and fallback.comparison_calls == 2
    fallback.proposal = Proposal(1, '{"id":1}', "policy", (1,), (3,), (-.7,))
    assign_advantages([root, good, bad, fallback])
    assert fallback.advantage_ready and fallback.imitation_weight == 0
    assert fallback.return_history == [(0, 0), (2, 5)]
    assert fallback.proposal.old_logprobs == (-.7,)


def test_frontier_respects_disabled_policy_prior():
    class Policy:
        def __init__(self, majority):
            self.majority = majority
        def propose(self, env, count, seed):
            actions = [0, 1, 2]+[self.majority]*5 if env.state.branch < 0 else [0]*count
            return [Proposal(a, json.dumps(env.action_dict(a))) for a in actions]

    class ThreeBranches(FreeDecisions):
        def clone(self):
            return ThreeBranches(self.state)
        def candidate_actions(self):
            return [0, 1, 2] if self.state.branch < 0 else super().candidate_actions()

    for majority in (1, 2):
        trace = SearchTrace()
        result = search(ThreeBranches(), Policy(majority), SearchConfig(lookahead=1, children=3,
                        expansions=2, force_kinds=(), policy_prior=False), trace=trace)
        selected = [e for e in trace.events if e["event"] == "selection"]
        assert result.nodes[selected[1]["node"]].proposal.action == 1


def test_tree_frontier_searches_a_smaller_unvisited_sibling_before_large_detours():
    @dataclass(frozen=True)
    class BranchState:
        route: tuple = ()
        remaining: int = 8
        terminated: bool = False

    class Repair:
        action_exhaustive = True
        def __init__(self,state=BranchState()):self.state=state
        def clone(self):return Repair(self.state)
        def limit_budget(self,n):self.state=replace(self.state,remaining=min(n,self.state.remaining))
        def key(self):return self.state
        def candidate_actions(self):return [] if self.state.terminated else [0,1] if not self.state.route or self.state.route[0]==0 else [0]
        def action_dict(self,a):return {"action":"ADVANCE","id":a}
        def parse_action(self,text):return json.loads(text)["id"]
        def info(self):
            solved=self.state.route[:2]==(1,0)
            return dict(objective=11 if solved else 9 if self.state.route[:1]==(1,) else 10,
                        best_objective=11 if solved else 10)
        def best_solution(self):return list(self.state.route)
        def step(self,a):
            assert a in self.candidate_actions()
            route=(*self.state.route,a);remaining=self.state.remaining-1
            self.state=BranchState(route,remaining,route[:2]==(1,0) or remaining==0)
            return None,0,self.state.terminated,False,{**self.info(),"invalid_action":False}

    class Policy:
        def propose(self,env,count,seed):
            return [Proposal(a,json.dumps(env.action_dict(a))) for a in env.candidate_actions()]

    config=SearchConfig(horizon=8,lookahead=2,children=2,overgenerate=1,expansions=4,resamples=1,force_kinds=())
    assert search(Repair(),Policy(),config).best.env.info()["best_objective"]==10
    result=search(Repair(),Policy(),replace(config,frontier_from_root=True))
    assert result.best.env.info()["best_objective"]==11
    assert result.root.children[1].attempts>0
