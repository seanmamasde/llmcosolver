from dataclasses import dataclass, replace
import json
import time

import pytest

from llmcosolver.api import Proposal
from llmcosolver.group_rollouts import collect_group


@dataclass(frozen=True)
class State:
    depth: int = 0
    branch: int = -1
    remaining: int = 8
    terminated: bool = False


class Env:
    def __init__(self, state=State()):
        self.state = state

    def clone(self):
        return Env(self.state)

    def info(self):
        return {"best_objective": (2+self.state.branch) if self.state.depth == 3 else 0}

    def best_solution(self):
        return [self.state.branch]*self.info()["best_objective"]

    def parse_action(self, text):
        return json.loads(text)["action"]

    def step(self, action):
        branch = action if self.state.depth == 0 else self.state.branch
        depth = self.state.depth+1
        self.state = State(depth, branch, 8-int(depth==3), depth==3)
        return None, 0, depth==3, False, {**self.info(), "invalid_action": False}


class Policy:
    def propose_batch(self, envs, seeds):
        return [Proposal(i%2 if env.state.depth==0 else 0,
                         json.dumps({"action":i%2 if env.state.depth==0 else 0}),
                         "policy", (1, 2), (3,), (-.5,)) for i,env in enumerate(envs)]


def test_delayed_reward_supervises_real_independent_paths_with_equal_budget():
    env = Env()
    result = collect_group(env, Policy(), group_size=4, decisions=3)
    assert result["best_sizes"] == [2,3,2,3]
    assert len(result["examples"]) == 12
    assert all(len(p)==3 for p in result["paths"])
    assert result["advantages"][0] < 0 < result["advantages"][1]
    assert env.state == State()
    assert all(x.old_logprobs == (-.5,) for x in result["examples"])


def test_incomplete_and_tied_groups_do_not_create_signal():
    assert collect_group(Env(), Policy(), group_size=4, decisions=2)["examples"] == []
    result = collect_group(Env(), Policy(), group_size=4, decisions=3, deadline=time.time()-1)
    assert result["complete"] is False and result["examples"] == []


def test_group_rejects_synthetic_proposals():
    class Synthetic(Policy):
        def propose_batch(self, envs, seeds):
            return [replace(p, origin="synthetic") for p in super().propose_batch(envs,seeds)]
    with pytest.raises(ValueError, match="actual policy"):
        collect_group(Env(), Synthetic(), group_size=2, decisions=3)


def test_true_actions_and_return_witness_replay_on_exact_environment():
    from extremal import make_env
    import random

    class Legal:
        def propose(self, env, count, seed):
            action=random.Random(seed).choice(env.candidate_actions())
            return [Proposal(action,json.dumps(env.action_dict(action)),"policy",(1,),(2,),(-.5,))]
    env=make_env('equiangular_lines',mode='sign',dimension=3,alpha='1/3',horizon=8)
    env.reset()
    original=env.key()
    result=collect_group(env,Legal(),group_size=4,decisions=24,seed=7)
    assert env.key()==original and result['complete']
    for path,solution,size in zip(result['paths'],result['solutions'],result['best_sizes'],strict=True):
        replay=env.clone()
        for move in path:
            assert replay.state==move['state']
            replay.step(move['proposal'].action)
        assert replay.best_solution()==solution and env.problem.verify(solution)
        assert replay.info()['best_objective']==size


def test_synthetic_or_baseline_actions_never_enter_group_updates():
    class Baseline:
        def propose_batch(self,envs,seeds):
            return [Proposal(0,'{"action":0}',"baseline") for _ in envs]
    with pytest.raises(ValueError,match='actual policy'):
        collect_group(Env(),Baseline(),group_size=2,decisions=3)


def test_certified_upper_stops_wasting_rollout_calls():
    class Solved(Env):
        def clone(self):return Solved(self.state)
        def info(self):return {'best_objective':3,'reference':{'upper':3}}
    class Never:
        def propose_batch(self,*args):raise AssertionError('solved roots need no generation')
    result=collect_group(Solved(),Never(),group_size=2,decisions=10)
    assert result['reasons']==['certified_upper','certified_upper']
    assert result['examples']==[] and result['complete']


def test_invalid_sample_ends_only_its_path_and_keeps_real_probability():
    from extremal import make_env

    class SometimesInvalid:
        def propose_batch(self, envs, seeds):
            values=[]
            for i,env in enumerate(envs):
                action=999 if i==0 and env.info()['objective']==0 else env.candidate_actions()[0]
                text='{"action":"BAD"}' if action==999 else json.dumps(env.action_dict(action))
                values.append(Proposal(None if action==999 else action,text,'policy',(1,),(2,),(-.7,)))
            return values
    env=make_env('equiangular_lines',mode='sign',dimension=2,alpha='1/2',horizon=8)
    env.reset()
    result=collect_group(env,SometimesInvalid(),group_size=2,decisions=8)
    assert result['reasons']==['invalid_action','certified_upper']
    assert result['returns']==[-1.,3.]
    assert len(result['paths'][0])==1
    assert result['advantages'][0]<0<result['advantages'][1]
    assert result['examples'][0].old_logprobs==(-.7,)
