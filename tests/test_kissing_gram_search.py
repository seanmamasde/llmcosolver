import json
from pathlib import Path

import pytest

from llmcosolver.api import Proposal, SearchConfig
from llmcosolver.kissing_gram import environment, packed
from llmcosolver.search import search
from extremal.problems.kissing_number.frame import frame


def root(d,points=(),turns=64):
    return dict(parameters={'dimension':d},points=points,remaining=turns,capacity=48,salt=517)


def test_search_from_blank_replays_exact_optimum_and_cannot_farm_gain():
    # Basis columns on the half grid realize A2, D3 and D4 independently of training.
    f=frame(4);known=[p for p in f.shell if p[0]<=2]
    assert len(known)==24
    class Teacher:
        def propose(self,env,count,seed):
            v=next((x for x in known if x not in env.state.points),None)
            text=packed('ADD',v) if v else packed('STOP')
            return [Proposal(text,text,'baseline')]
    env=environment(root(4));result=search(env,Teacher(),SearchConfig(horizon=32,lookahead=32,expansions=32,force_kinds=()))
    assert result.best.env.info()['best_objective']==24 and env.problem.verify(result.solution)
    e=result.best.env.clone();a=packed('REMOVE',known[0]);e.step(a)
    assert e.step(packed('ADD',known[0]))[1]==0 and e.state.best==result.best.env.state.best
    assert not env.state.points


def test_off_menu_point_can_be_added_and_all_remove_identities_survive_reordering():
    f=frame(3);a,b=f.shell[0],f.shell[-1]
    x=next(v for p in f.shell for n in f.shell[:30] if (v:=f.reflect(p,n)) and v not in f.index)
    env=environment(root(3));cmd=packed('ADD',x)
    assert cmd not in env.candidate_actions() and env.is_legal(cmd);env.step(cmd)
    assert env.problem.verify(env.best_solution())
    assert env.step(cmd)[-1]['invalid_action'] and env.info()['objective']==1
    remain=env.state.remaining; best=env.best_solution();assert env.step(packed('REMOVE',x))[1]==0 and env.state.remaining==remain-1
    assert env.step(packed('ADD',x))[1]==0 and env.best_solution()==best
    ready=environment(root(3,(a,b)));other=environment(root(3,(b,a)))
    assert ready.key()==other.key() and ready.messages()==other.messages()
    for bad in ('null','{"action":"ADD","p":[1,0,0,true]}','{"action":"REMOVE","id":0}',{'action':'REMOVE','p':[0,0,0,0]}):
        assert ready.parse_action(bad) is None
    for d in (1,2,3,4,5):
        e=environment(root(d,turns=2)); original=e.clone()
        for act in e.candidate_actions():assert e.is_legal(act)
        assert e.step(-1)[-1]['invalid_action'];assert e.state.remaining==1
        assert e.step(-1)[3] and not e.state.terminated
        assert original.step(packed('STOP'))[2] and original.state.remaining==1
        with pytest.raises(RuntimeError): e.step(-1)


def test_one_step_features_are_exact_and_teacher_fields_are_unobservable():
    f=frame(4);state=tuple(x for x in f.shell if x[0]<=2)[:7];env=environment(root(4,state));adds,removes=env.menu(16)
    before,_=f.choices(state)
    for p,count in removes:
        after,_=f.choices(tuple(v for v in state if v!=p))
        assert count==(after & ~before).bit_count()-1
    for p,count in adds:
        assert env.is_legal(packed('ADD',p))
        after,_=f.choices((*state,p));assert count==after.bit_count()
    assert environment({**root(4,state),'teacher':[1],'target_solution':[2]}).messages()==env.messages()
    assert json.loads(env.messages()[1]['content'])['goal']==24
    assert json.loads(environment(root(5)).messages()[1]['content'])['goal']==41


def test_intrinsic_chart_agrees_after_reflection_and_permutation(monkeypatch):
    pytest.importorskip('pynauty')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'examples/gemma4_kissing'))
    from intrinsic_frame import normalize

    f=frame(4)
    points=tuple(v for v in f.shell if v[0]<=2)[1:]
    normal=next(v for v in f.shell if v[0]==6)
    rotated=tuple(f.reflect(v,normal) for v in reversed(points))
    a,info=normalize(root(4,points))
    b,other=normalize(root(4,rotated))
    assert info['normalized'] and other['normalized']
    assert environment(a).key()==environment(b).key() and environment(a).messages()==environment(b).messages()
    short=root(4,points[:2])
    assert normalize(short)==(short,dict(normalized=False,reason='no_spanning_basis_in_root'))
