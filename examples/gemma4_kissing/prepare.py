"""Collect exact construction and repair demonstrations in the rational Gram chart."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from itertools import product
import json
from math import gcd, isqrt
from pathlib import Path
import random
import shutil

from extremal import get_problem, load_witnesses
from extremal.problems.kissing_number.equivalence import exact_gram_key
from extremal.problems.kissing_number.frame import frame, point
from llmcosolver.kissing_gram import environment, packed


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def chart_point(d, vector):
    if d==1: return (1,vector[0])
    if d==2:
        x,y=vector
        return point([2,2*x-y,2*y-x],2)
    sq=2*sum(x*x for x in vector); q=isqrt(sq)
    if q*q!=sq: raise ValueError('irrational normalized column in this chart')
    return point([q,*[x-y for x,y in zip(vector,vector[1:])],vector[-2]+vector[-1]],d)


def geometry(d,pts):
    # Include the signs of the Gram entries. Only simultaneous isometries preserve kissing codes.
    return hashlib.sha256(exact_gram_key(frame(d).gram(pts))).hexdigest()


def load_parents(path):
    bank={d:[] for d in range(1,6)}
    audit=Counter(); provenance=[]
    for r in load_witnesses('kissing_number',path=path,dimension_range=(1,5),verify=True):
        d=r['parameters']['dimension'];audit[f'verified_legacy_d{d}']+=1
        metric=r['parameters'].get('metric')
        if metric and metric!=([[2,-1],[-1,2]] if d==2 else [[int(i==j) for j in range(d)] for i in range(d)]):
            raise ValueError('legacy metric has no implemented basis map')
        try:pts=tuple(chart_point(d,v) for v in r['solution']['vectors'])
        except ValueError:
            audit[f'excluded_nonrepresentable_d{d}']+=1;continue
        add_parent(bank,d,pts)
        provenance.append(dict(dimension=d,source=r.get('source'),geometry=geometry(d,pts)))
    # Rational twelve-point cyclic (0,+/-a,+/-b) families with 2(a*a+b*b) square.
    for a in range(1,540):
        for b in range(a+1,isqrt(3*a*a)+1):
            v=2*(a*a+b*b)
            if gcd(a,b)!=1 or isqrt(v)**2!=v:continue
            pts=[]
            for x,y in product((-a,a),(-b,b)):
                pts.extend(chart_point(3,row) for row in ((0,x,y),(y,0,x),(x,y,0)))
            add_parent(bank,3,tuple(pts));audit['additional_rational_cyclic_d3']+=1
    for v in frame(2).shell:
        rotated=tuple(frame(2).reflect(x,v) for x in bank[2][0]);add_parent(bank,2,rotated)
    assert [len(bank[d][0]) for d in range(1,6)]==[2,6,12,24,40] and len(bank[5])==4
    return bank,dict(counts=dict(audit),accepted_legacy=provenance)


def add_parent(bank,d,pts):
    pts=tuple(sorted(pts)); p=get_problem('kissing_number',dimension=d); f=frame(d)
    assert len(pts)==p.reference.lower and all(f.unit(v) for v in pts) and p.verify({'gram':f.gram(pts)})
    if pts not in bank[d]:bank[d].append(pts)


def trajectory(task):
    d,target,mode,seed=task; rng=random.Random(seed);f=frame(d);n=len(target); cap=48;turns=64
    if mode=='empty':keep=[]
    elif mode=='one_hole':keep=rng.sample(target,n-1)
    elif mode=='growth':keep=rng.sample(target,rng.randrange(max(1,n//4),n-1) if n>2 else 1)
    else:
        # A decoy must fit the retained core and actually block a missing target point.
        decoys=None
        for _ in range(30):
            keep=rng.sample(target,rng.randint(max(1,n//4),max(1,n*3//4)))
            extra=[v for v in f.shell if v not in target and all(f.compatible(v,w) for w in keep)
                   and any(not f.compatible(v,w) for w in target)]
            rng.shuffle(extra); decoys=[]
            for v in extra:
                if all(f.compatible(v,w) for w in decoys): decoys.append(v)
                if len(decoys)==2:break
            if decoys:break
        if not decoys:return None
        keep+=decoys
        # Add any compatible original points until every missing one conflicts with a decoy.
        keep += [v for v in target if v not in keep and all(f.compatible(v,w) for w in decoys)]
        if len(keep)>=n:return None
    root=dict(parameters={'dimension':d},points=sorted(keep),salt=rng.randrange(2**31),remaining=turns,capacity=cap)
    env=environment(root); assert env.problem.verify(env.best_solution())
    removed=[v for v in keep if v not in target];added=[v for v in target if v not in keep];rng.shuffle(removed);rng.shuffle(added)
    actions=[packed('REMOVE',v) for v in removed]+[packed('ADD',v) for v in added]+[packed('STOP')]
    assert len(actions)<=turns
    rows=[]
    for a in actions:
        state=env.state
        row={**root,'points':state.points,'best':state.best,'remaining':state.remaining,'action':json.loads(a),
             'kind':json.loads(a)['action'],'messages':[*env.messages(),{'role':'assistant','content':a}]}
        row['example_id']=digest([row['messages']]); rows.append(row)
        assert env.is_legal(a) and not env.step(a)[-1]['invalid_action']
    assert env.state.terminated and env.state.points==tuple(sorted(target)) and env.problem.verify(env.best_solution())
    episode=dict(id=digest([root,actions]),root=root,actions=actions,target_size=n,mode=mode,
                 root_geometry=geometry(d,root['points']),parent_geometry=geometry(d,target),
                 root_menu_adds=len(environment(root).menu(16)[0]),decoys=len(removed))
    return episode,rows


def dump_gz(path,rows):
    with gzip.open(path,'wt',compresslevel=2) as f:
        for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--bounds',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=False)
    cohn=json.loads(args.bounds.read_text()); assert len(cohn['bounds'])==48
    bank,audit=load_parents(args.source);rng=random.Random(20261124)
    for d in bank:
        ref=get_problem('kissing_number',dimension=d).reference
        assert [ref.lower,ref.upper]==cohn['bounds'][str(d)]
    train=[]
    for d,count in ((1,48),(2,360),(3,1500)):
        for i in range(count):
            mode=('repair','repair','growth','one_hole','repair','growth','empty')[i%7] if d>1 else ('empty','one_hole')[i%2]
            target=rng.choice(bank[d]);train.append((d,target,mode,rng.randrange(2**53)))
    valid=[(4,bank[4][0],m,rng.randrange(2**53)) for _ in range(32) for m in ('one_hole','growth','repair')]
    valid.insert(0,(4,bank[4][0],'empty',rng.randrange(2**53)))
    manifest=dict(format='kissing.gram-repair.v1',seed=20261124,splits={},bounds=cohn,capacity=48,source_audit=audit)
    episodes={}; train_geoms=set()
    for name,tasks in [('train',train),('validation',valid)]:
        ep=[];rows=[];seen=set(); seen_geom=set()
        with ProcessPoolExecutor(args.workers) as pool:
            for item in pool.map(trajectory,tasks,chunksize=4):
                if item is None:continue
                e,rr=item;geom=e['root_geometry']
                # The empty root is an explicit dimension-conditioned challenge. Other validation
                # roots must be new geometries even when embedded in a larger dimension.
                if name=='validation' and e['mode']!='empty' and (geom in train_geoms or geom in seen_geom):continue
                if e['id'] in seen:continue
                seen.add(e['id']); seen_geom.add(geom); ep.append(e);rows.extend(rr)
        if name=='train':train_geoms=seen_geom
        rng.shuffle(rows)
        manifest['splits'][name]=dict(trajectories=len(ep),actions=len(rows),root_classes=len(seen_geom),
            parent_classes=len({e['parent_geometry'] for e in ep}),modes=dict(Counter(e['mode'] for e in ep)),
            actions_sha256=dump_gz(args.out/f'{name}.jsonl.gz',rows),sha256=dump_gz(args.out/f'{name}_trajectories.jsonl.gz',ep))
        assert all(any(e['mode']==m for e in ep) for m in ('empty','growth','repair'))
        episodes[name]=ep
    test=[]
    for i,parent in enumerate(bank[5]):
        root=dict(parameters={'dimension':5},points=parent,salt=781+31*i,capacity=48,remaining=64)
        env=environment(root);assert env.problem.verify(env.best_solution()) and len(env.state.points)==40
        test.append(dict(id=digest(root),root=root,mode='record',root_geometry=geometry(5,parent),target_size=41))
    assert len({t['root_geometry'] for t in test})==4
    manifest['splits']['ood']=dict(trajectories=len(test),actions=0,sha256=dump_gz(args.out/'ood_trajectories.jsonl.gz',test))
    manifest['frame_code_sha256']=hashlib.sha256(Path(sys_frame()).read_bytes()).hexdigest()
    manifest['protocol_code_sha256']=hashlib.sha256(Path(environment.__code__.co_filename).read_bytes()).hexdigest()
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copy2(args.bounds,args.out/'cohn_bounds.json')
    print(json.dumps(dict(splits=manifest['splits'],counts=audit['counts']),indent=2),flush=True)


def sys_frame():
    import extremal.problems.kissing_number.frame as module
    return module.__file__


if __name__=='__main__':main()
