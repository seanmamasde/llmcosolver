"""Freeze record-start and lower-cardinality transfer cases before neural evaluation."""
import argparse
from collections import defaultdict,Counter
from pathlib import Path
from random import Random
import json

import numpy as np
from extremal.problems.kissing_number.layers import load_layers, verify_layers
from extremal.problems.kissing_number.patch import indices
from llmcosolver.kissing_exchange import environment
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import digest
from llmcosolver.supervised_sft import atomic_json


def case_bank(directory, count=8, seed=20261124):
    cases=[];sources={}
    for d in (32,33,34,35):
        path=directory/f'd{d}.npz';code=load_layers(path);base=code['explicit'];ref=verify_layers(code)
        sources[str(d)]=dict(sha256=file_digest(path),reference=ref)
        with np.load(directory/f'd{d}_challengers.npz',allow_pickle=False) as z:
            X=z['points'];masks=[int.from_bytes(v.tobytes(),'little') for v in z['masks']]
        by=defaultdict(list);idx=defaultdict(list)
        for j,m in enumerate(masks):by[m].append(j)
        for m in by:
            for bit in indices(m):idx[bit].append(m)
        groups=sorted(by,key=lambda m:(m.bit_count(),m));small=[m for m in groups if 0<m.bit_count()<=6]
        rng=Random(seed+7193*d)
        for number in range(count):
            k=rng.choice(small);near=[m for i in indices(k) for m in idx[i]];rng.shuffle(near);cap=rng.randint(8,18)
            for m in near[:100]:
                if (k|m).bit_count()<=cap:k|=m
            parents=list(indices(k));ch=[j for m in {m for i in parents for m in idx[i]} if not m&~k for j in by[m]]
            rng.shuffle(ch);ch=ch[:38]+list(by.get(0,()))
            # At most 16 unblocked proposals are displayed. All direct additions remain eligible across the tree.
            entries=[('parent',p,base[p].tolist()) for p in parents]+[('candidate',j,X[j].tolist()) for j in ch]
            rng.shuffle(entries);initial=[i for i,e in enumerate(entries) if e[0]=='parent']
            full=dict(dimension=d,points=[v for _,_,v in entries],selected=initial,fixed=ref-len(parents),salt=rng.randrange(2**31),remaining=64)
            origin=digest([d,full,seed]);modes=('record','recovery')
            for kind in modes:
                row=dict(full)
                if kind=='recovery':
                    losses=min(len(initial),rng.randint(2,6));row['selected']=rng.sample(initial,len(initial)-losses)
                env=environment(row);assert env.patch.feasible(env.state.selected)
                cases.append(dict(id=digest([origin,kind]),dimension=d,root=row,mode=kind,known=ref,
                    initial=env.info()['objective'],target=ref+(kind=='record'),seed=rng.randrange(2**31),
                    released=parents,stock_sha256=sources[str(d)]['sha256'],source_graph=origin))
    return dict(format='finite-gram-exchange-cases.v1',seed=seed,cases=cases,sources=sources)


def materialize(code,case,env):
    explicit_archive='points' in code
    original=code['points'] if explicit_archive else code['explicit']
    s=env.state.best;keep=np.ones(len(original),dtype=bool);keep[case['released']]=False
    rows=np.array([case['root']['points'][j] for j in indices(s)],dtype=np.int16).reshape(-1,case['dimension'])
    if explicit_archive:
        G=code.get('metric',np.eye(case['dimension'],dtype=np.int16));anchor=original[keep];left=rows.astype(np.int64)@G
        wide=original.astype(np.int32);norm=((wide@G)*wide).sum(1)
        assert np.all(norm==norm[0]) and np.all((left*rows).sum(1)==norm[0])
        assert rows.shape[1]*int(np.abs(left).max(initial=0))*int(np.abs(original).max())<2**24
        transformed=left.astype(np.float32);cut=int(norm[0])//2
        for i in range(0,len(anchor),16384):
            if (transformed@anchor[i:i+16384].T.astype(np.float32)>cut).any():raise ValueError('patch conflicts with a frozen direction')
        inside=left@rows.T;np.fill_diagonal(inside,0);assert np.all(inside<=cut)
        final=np.vstack((anchor,rows));assert len(final)==env.info()['best_objective']
        return dict(points=final,metric=G)
    witness={**code,'explicit':np.vstack([code['explicit'][keep],rows])}
    if verify_layers(witness) != env.info()['best_objective']:
        raise ValueError('reconstructed transfer size differs')
    return witness


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('codes',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--count',type=int,default=8);args=ap.parse_args()
    bank=case_bank(args.codes,args.count);atomic_json(args.output,bank);print(len(bank['cases']),bank['sources'])
