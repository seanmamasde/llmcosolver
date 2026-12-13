"""Collect exact single-step exchange teachers and held-out growth tasks on disjoint dimensions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from math import gcd
from pathlib import Path
from random import Random
import sys

import pynauty
from extremal import load_witnesses
from extremal.problems.kissing_number.patch import indices
from llmcosolver.kissing_exchange import action,environment

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'solvers'))
from clique import CliqueSolver,Stopped


def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save_gz(path,rows):
    with gzip.open(path,'wt',compresslevel=2) as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def root_graph(env):
    n=len(env.patch.points);mask=env.state.selected
    a={i:list(indices(v)) for i,v in enumerate(env.patch.conflicts)}
    parts=[set(indices(mask)),set(indices(env.patch.all^mask))]
    return hashlib.sha256(pynauty.certificate(pynauty.Graph(n,adjacency_dict=a,vertex_coloring=[s for s in parts if s]))).hexdigest()


def rollout(task):
    parent,seed=task;rng=Random(seed);d=parent['parameters']['dimension'];metric=parent['parameters'].get('metric')
    vectors=parent['solution']['vectors'];width=len(vectors[0]);assert width==d
    sample=rng.sample(vectors,min(len(vectors),rng.randint(10,23)))
    target={tuple(x//gcd(*v) for x in v) for v in sample};pool=set(target);want=len(pool)+rng.randint(9,23)
    for _ in range(120):
        v=list(rng.choice(sample));kind=rng.randrange(4)
        if kind==0:rng.shuffle(v)
        elif kind==1:v=[rng.choice((-1,1))*x for x in v]
        elif kind==2:
            v=[8*x for x in v];v[rng.randrange(width)]+=rng.choice((-2,-1,1,2))
        else:
            u=rng.choice(sample);v=[x+rng.choice((1,2))*y for x,y in zip(v,u)]
        if any(v):pool.add(tuple(x//gcd(*v) for x in v))
        if len(pool)>=want:break
    pool=sorted(pool);rng.shuffle(pool);row=dict(dimension=d,points=pool,selected=[],fixed=0,salt=rng.randrange(2**31),remaining=32)
    if metric is not None:row['metric']=metric
    e=environment(row);known=[i for i,v in enumerate(pool) if v in target];graph=[e.patch.all&~(m|1<<i) for i,m in enumerate(e.patch.conflicts)]
    if seed%4:
        avail=list(range(len(pool)));rng.shuffle(avail);mask=0
        for i in avail:
            if not e.patch.conflicts[i]&mask:mask|=1<<i
        row['selected']=list(indices(mask))
    else:row['selected']=rng.sample(known,rng.randrange(max(1,len(known)//2)))
    solver=CliqueSolver(graph,max_nodes=4000)
    try:optimum=solver.maximum(known)
    except Stopped:optimum=solver.best
    env=environment(row);begin=env.state.selected.bit_count();end=len(optimum)
    if end<=begin:return None
    wanted=sum(1<<i for i in optimum);actions=[];rr=[];gid=root_graph(env);episode=digest([row,seed]);initial=env.state.selected
    while env.state.selected.bit_count()<end and env.state.remaining>1:
        missing=list(indices(wanted&~env.state.selected))
        if not missing:break
        # Prefer visible target moves, preserving an exact path to the offline solution.
        visible={env.action_dict(a).get('id') for a in env.candidate_actions() if env.action_dict(a)['action']=='PLACE'}
        j=min(missing,key=lambda i:(i not in visible,(env.patch.conflicts[i]&env.state.selected).bit_count(),rng.random()));a=action('PLACE',j)
        s=env.state;r={**row,'selected':list(indices(s.selected)),'best':list(indices(s.best)),'remaining':s.remaining,'kind':'PLACE','parameters':{'dimension':d},'example_id':digest([episode,len(actions)]),'messages':[*env.messages(),{'role':'assistant','content':a}]};rr.append(r);actions.append(a)
        assert env.is_legal(a) and not env.step(a)[-1]['invalid_action']
    if env.state.best.bit_count()!=end:return None
    stop=action('STOP');s=env.state;rr.append({**row,'selected':list(indices(s.selected)),'best':list(indices(s.best)),'remaining':s.remaining,'kind':'STOP','parameters':{'dimension':d},'example_id':digest([episode,len(actions)]),'messages':[*env.messages(),{'role':'assistant','content':stop}]});actions.append(stop)
    assert env.is_legal(stop) and env.patch.feasible(env.state.best)
    return dict(id=episode,geometry=gid,root=row,actions=actions,target_size=end,initial_size=begin,
                mode='repair' if all(v&initial for i,v in enumerate(env.patch.conflicts) if not(initial>>i&1)) else 'growth'),rr


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);train={3,4,6,7,9,10,13,14,15};val={5,8,16};parents={}
    for p in load_witnesses('kissing_number',args.source,dimension_range=(3,16),verify=False):
        d=p['parameters']['dimension'];v=p['solution'].get('vectors');
        if d in train|val and d not in parents and v and len(v[0])==d:
            from extremal import get_problem
            prob=get_problem('kissing_number',**p['parameters']);assert prob.verify(p['solution']) and len(v)==prob.reference.lower;parents[d]=p
    assert set(parents)==train|val
    seen=set();manifest={'format':'kissing.local-exchange.v1','splits':{},'train_dimensions':sorted(train),'validation_dimensions':sorted(val),'record_dimensions_excluded':[32,33,34,35]}
    for split,ds,count in [('train',train,300),('validation',val,50)]:
        tasks=[(parents[d],20261124+131071*j+997*d) for j in range(count) for d in sorted(ds)];episodes=[];actions=[]
        with ProcessPoolExecutor(args.workers) as workers:
            for result in workers.map(rollout,tasks,chunksize=4):
                if result is None:continue
                ep,rows=result
                if ep['geometry'] in seen:continue
                seen.add(ep['geometry']);episodes.append(ep);actions+=rows
        Random(72118).shuffle(actions)
        manifest['splits'][split]=dict(episodes=len(episodes),actions=len(actions),dimensions=dict(Counter(e['root']['dimension'] for e in episodes)),
            modes=dict(Counter(e['mode'] for e in episodes)),actions_sha256=save_gz(args.out/f'{split}.jsonl.gz',actions),
            sha256=save_gz(args.out/f'{split}_trajectories.jsonl.gz',episodes))
        assert {e['root']['dimension'] for e in episodes}==ds and len(actions)>64
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2),flush=True)
