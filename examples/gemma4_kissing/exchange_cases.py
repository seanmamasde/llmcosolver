"""Freeze record-start and lower-cardinality transfer cases before neural evaluation."""
import argparse
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np
from extremal.certificates import integer_coordinates
from extremal.problems.kissing_number.exterior import (
    compatible_with_exterior,
    price_exterior,
)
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


def coordinate_case(path, released, candidates, *, seed=17, horizon=64):
    """Build a finite exchange from explicit directions and local alternatives."""
    checksum = file_digest(path)
    with np.load(path, allow_pickle=False) as archive:
        d, points, metric = integer_coordinates(archive)
    released = list(released)
    if (points.shape[1] != d or not released or len(set(released)) != len(released)
            or any(type(i) is not int or not 0 <= i < len(points) for i in released)):
        raise ValueError('expected distinct in-range row IDs in ambient coordinates')
    selected = points[released].tolist()
    frozen = np.delete(points, released, axis=0).tolist()
    stock, ids = price_exterior(metric.tolist(), [*selected, *candidates], selected, frozen)
    root = {'dimension': d, 'metric': metric.tolist(), 'points': stock, 'selected': ids,
            'fixed': len(frozen), 'salt': seed, 'remaining': horizon}
    return {'id': digest([checksum, released, root]), 'cohort': 'local', 'seed': seed,
            'dimension': d, 'root': root, 'released': released, 'stock_sha256': checksum}


def materialize(code, case, env):
    if 'points' in code:
        chosen = [env.patch.points[j] for j in indices(env.state.best)]
        d, original, metric = integer_coordinates(code)
        released = case['released']
        if (env.patch.dimension != d or original.shape[1] != d or len(set(released)) != len(released)
                or any(type(i) is not int or not 0 <= i < len(original) for i in released)
                or not np.array_equal(metric, case['root'].get('metric', np.eye(d, dtype=int)))):
            raise ValueError('invalid explicit exchange coordinates')
        anchor = np.delete(original, released, axis=0)
        if len(anchor) != env.offset or len(compatible_with_exterior(metric, chosen, anchor)) != len(chosen):
            raise ValueError('patch conflicts with the frozen exterior or its size differs')
        rows = np.asarray(chosen, dtype=object).reshape(-1, d)
        return {'points': np.vstack((anchor, rows)), 'metric': metric}
    keep=np.ones(len(code['explicit']),dtype=bool);keep[case['released']]=False
    rows=np.array([case['root']['points'][j] for j in indices(env.state.best)],dtype=np.int16).reshape(-1,case['dimension'])
    witness={**code,'explicit':np.vstack([code['explicit'][keep],rows])}
    if verify_layers(witness) != env.info()['best_objective']:
        raise ValueError('reconstructed transfer size differs')
    return witness


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('codes',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--count',type=int,default=8);args=ap.parse_args()
    bank=case_bank(args.codes,args.count);atomic_json(args.output,bank);print(len(bank['cases']),bank['sources'])
