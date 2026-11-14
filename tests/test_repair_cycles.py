from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
import sys

import pytest

pytest.importorskip("pynauty")
sys.path.insert(0,str(Path(__file__).parents[1]/"examples/gemma4_equiangular"))
from prepare_repair_cycles import geometry, transport, validate
from llmcosolver.api import Proposal, SearchConfig
from llmcosolver.equiangular_jammed import REPAIR_PROMPT, environment, failed_teacher_ids, teacher_rows
from llmcosolver.equiangular_sign import signed
from llmcosolver.geometry import seidel_key
from llmcosolver.repair_planning import observe, set_context
from llmcosolver.search import search
from llmcosolver.search_trace import SearchTrace
from test_equiangular_jammed import jammed_fixture


def test_geometry_history_uses_switching_and_permutation_and_honest_budget():
    root,_,_=jammed_fixture()
    root={**root,"prompt_version":REPAIR_PROMPT}
    assert geometry(root)==geometry({**root,"parameters":{**root["parameters"],"dimension":root["parameters"]["dimension"]+1}})
    env=environment(root)
    status,history,_=observe(env,{})
    assert not status["geometry_seen"] and not status["no_progress_return"]
    matrix=signed(root["solution"]["seidel"],random.Random(93))
    changed=environment({**root,"solution":{**root["solution"],"seidel":matrix},
                         "best_solution":{**root["solution"],"seidel":matrix},"remaining":root["remaining"]-2})
    revisited,_,_=observe(changed,history)
    assert revisited["geometry_seen"] and revisited["no_progress_return"]
    assert seidel_key(matrix)==seidel_key(env.state.matrix)
    context=set_context(changed,revisited,remaining=17,budget_kind="trajectory_decisions")
    assert json.loads(changed.messages()[1]["content"])["repair_status"]==context
    with pytest.raises(ValueError,match="actual state"):
        changed.set_planning_context({**context,"remaining_turns":999})
    clone=changed.clone()
    clone.step(4)
    assert clone.planning_context is None and changed.planning_context==context


def test_signed_permutation_transports_all_teacher_actions_and_tight_budget():
    root,actions,target=jammed_fixture()
    matrix=signed(root["solution"]["seidel"],random.Random(41))
    transformed={**root,"solution":{**root["solution"],"seidel":matrix},
                 "best_solution":{**root["solution"],"seidel":matrix},"remaining":192}
    transported=transport(environment(root),environment(transformed),actions)
    value=validate(dict(id="fixture",root=transformed,actions=transported,target_size=target,source_geometry="fixture"))
    assert value["required_turns"]<=min(value["budget_variants"])<=192
    rows=teacher_rows(value["root"],value["actions"],target)
    assert rows[0]["continuation_checkpoint"]
    assert all(environment(row).messages()==row["messages"][:-1] for row in rows)
    assert all(r["planning_context"]["inference_calls_remaining"]==256-i for i,r in enumerate(rows))


def test_teacher_requires_complete_group_and_full_known_target():
    root={"trajectory_id":"same","teacher_target":12}
    group={"complete":True,"initial_size":9,"best_sizes":[10]*8}
    assert failed_teacher_ids([group],[root])==["same"]
    assert failed_teacher_ids([{**group,"complete":False}],[root])==[]
    assert failed_teacher_ids([{**group,"best_sizes":[12]+[10]*7}],[root])==[]


def test_repair_trace_replays_every_prompt_and_new_state(tmp_path):
    from llmcosolver import RandomPolicy
    from llmcosolver.inspect_search_trace import inspect
    root,_,_=jammed_fixture()
    root={**root,"prompt_version":REPAIR_PROMPT}
    trace=SearchTrace(case={"id":"fixture","root":root},completed_round=0)
    class Policy(RandomPolicy):
        def propose(self,env,count,seed):
            trace("prompt",messages=env.messages(),candidate_limit=64)
            return super().propose(env,count,seed)
    result=search(environment(root),Policy(),SearchConfig(lookahead=2,children=4,overgenerate=1,
                  expansions=20,force_kinds=(),repair_planning=True),trace=trace)
    path=tmp_path/"trace.jsonl.gz"
    trace.save(path)
    audit=inspect(path,environment)
    assert audit["verified_prompts"]==result.calls and audit["replayed_nodes"]==len(result.nodes)
    assert audit["complete_trace"]


def test_goal_distinguishes_published_bound_and_empty_state_is_valid():
    root=dict(parameters={"dimension":18,"alpha":"1/5"},solution={"seidel":[],"alpha":"1/5"},
              remaining=192,horizon=192,max_points=96,prompt_version=REPAIR_PROMPT)
    env=environment(root)
    status=env.planning_info()
    assert status["published_lower_bound"]==57 and status["next_goal"]==58
    assert not status["proven_optimum"]


def test_repeated_root_keeps_each_sampled_teacher_budget():
    from llmcosolver.equiangular_jammed import Curriculum
    root,actions,target=jammed_fixture()
    value=validate(dict(id="same",root=root,actions=actions,target_size=target,source_geometry="fixture"))
    curriculum=object.__new__(Curriculum)
    curriculum.repair_cycles=True
    curriculum.cfg={"expert_actions_per_rank":2}
    curriculum.by_id={"same":value}
    curriculum.teacher_cache={}
    budgets=[value["required_turns"],192]
    roots=[dict(trajectory_id="same",teacher_target=target,remaining_budget=b) for b in budgets]
    group=dict(complete=True,initial_size=root["initial_size"],best_sizes=[root["initial_size"]]*8)
    rows,_=curriculum.teachers([group,group],roots,17)
    assert [r["remaining"] for r in rows]==budgets


def test_search_escapes_refill_and_continues_after_new_jam_and_sampled_stop():
    @dataclass(frozen=True)
    class State:
        name:str="A"
        best:int=10
        remaining:int=20
        terminated:bool=False

    class Env:
        sizes=dict(A=10,B=9,C=8,D=11,E=10,F=12)
        transitions={"A":{4:"B",3:"A"},"B":{0:"A",4:"C"},"C":{0:"D"},
                     "D":{4:"E",3:"D"},"E":{0:"F"},"F":{3:"F"}}
        action_exhaustive=True
        def __init__(self,state=State()):self.state=state
        def clone(self):return Env(self.state)
        def key(self):return self.state
        def limit_budget(self,n):self.state=replace(self.state,remaining=min(n,self.state.remaining))
        def candidate_actions(self):return list(self.transitions[self.state.name])
        def is_legal(self,a):return a in self.candidate_actions()
        def action_dict(self,a):return {"action":a}
        def parse_action(self,text):return json.loads(text)["action"]
        def info(self):return dict(objective=self.sizes[self.state.name],best_objective=self.state.best)
        def best_solution(self):return list(range(self.state.best))
        def planning_info(self):
            s=self.state
            return dict(geometry_key=s.name.encode(),current_size=self.sizes[s.name],best_size=s.best,
                        certified_upper_bound=None,next_goal=s.best+1,proven_optimum=False,
                        jammed=s.name in "ADF",remaining_turns=s.remaining,completion_lower_bound=None)
        def set_planning_context(self,value):self.context=value
        def step(self,a):
            name=self.transitions[self.state.name][a]
            self.state=State(name,max(self.state.best,self.sizes[name]),self.state.remaining-1,a==3)
            return None,0,a==3,not self.state.remaining,{**self.info(),"invalid_action":False}

    class Policy:
        d_calls=0
        def propose(self,env,count,seed):
            name=env.state.name
            if name=="D":
                self.d_calls+=1
                actions=[3] if self.d_calls==1 else [4]
            elif name=="B":actions=[0,0,0,4]
            else:actions=[next(iter(env.transitions[name]))]
            return [Proposal(a,json.dumps(env.action_dict(a))) for a in actions]

    trace=SearchTrace()
    result=search(Env(),Policy(),SearchConfig(horizon=20,lookahead=8,children=4,overgenerate=1,
                  expansions=7,resamples=2,force_kinds=(),repair_planning=True),trace=trace)
    assert result.best.env.info()["best_objective"]==12
    assert any(n.env.state.name=="A" and n.planning["no_progress_return"] for n in result.nodes)
    assert any(n.env.state.name=="D" and n.attempts==2 for n in result.nodes)
    calls=[e for e in trace.events if e["event"]=="planning_context"]
    assert [c["context"]["inference_calls_remaining"] for c in calls]==list(range(7,7-result.calls,-1))
    assert all(n.proposal.origin=="policy" for n in result.nodes[1:])
    assert result.planning_stats["non_root_jam_geometries"]==2
    assert result.planning_stats["non_root_jam_actions"]=={"3":2,"4":1}
    assert result.planning_stats["incumbent_jam_actions"]=={"3":2,"4":1}
    assert result.planning_stats["no_progress_return_edges"]>=1
    Env.sizes={**Env.sizes,"D":9}
    weaker=search(Env(),Policy(),SearchConfig(horizon=20,lookahead=8,children=4,overgenerate=1,
                   expansions=7,resamples=2,force_kinds=(),repair_planning=True))
    assert weaker.planning_stats["non_root_jam_actions"]=={"3":2,"4":1}
    assert weaker.planning_stats["incumbent_jam_actions"]=={"3":1}


def test_certified_completion_continues_across_focus_windows():
    from test_search_evidence import FreeDecisions, MajorityPolicy
    class Env(FreeDecisions):
        def clone(self):return Env(self.state)
        def planning_info(self):
            size=self.info()["objective"]
            return dict(geometry_key=str(self.state).encode(),current_size=size,best_size=size,
                        certified_upper_bound=None,next_goal=3,proven_optimum=False,jammed=False,
                        remaining_turns=self.state.remaining,completion_lower_bound=3)
        def set_planning_context(self,value):self.context=value
    trace=SearchTrace()
    result=search(Env(),MajorityPolicy(),SearchConfig(horizon=10,lookahead=2,expansions=4,children=2,
                  overgenerate=4,resamples=1,force_kinds=(),policy_prior=True,repair_planning=True),trace=trace)
    assert result.best.env.info()["best_objective"]==3
    assert any(s.get("order")=="certified_completion_continuation"
               for e in trace.events if e["event"]=="selection" for s in e["traversal"])
    assert result.calls==4
