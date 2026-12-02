"""Present congruent partial codes in the same rational Gram chart when they span a D basis."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
from math import lcm
from pathlib import Path
import time

import pynauty

from extremal.problems.kissing_number.frame import frame
from llmcosolver.kissing_gram import environment
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import digest
from llmcosolver.supervised_sft import atomic_json


def canonical_order(gram):
    n=len(gram)
    edges=defaultdict(list)
    for i,j in combinations(range(n),2):
        edges[gram[i][j]].append((i,j))
    if not edges:
        return list(range(n))
    omitted=max(edges,key=lambda label:(len(edges[label]),label))
    adjacency={i:[] for i in range(n)}
    colors=[set(range(n))]
    for label in sorted(k for k in edges if k!=omitted):
        nodes=set()
        for i,j in edges[label]:
            k=len(adjacency)
            adjacency[k]=[i,j]
            adjacency[i].append(k)
            adjacency[j].append(k)
            nodes.add(k)
        colors.append(nodes)
    graph=pynauty.Graph(len(adjacency),adjacency_dict=adjacency,vertex_coloring=colors)
    return [i for i in pynauty.canon_label(graph) if i<n]


def normalize(root):
    env=environment(root)
    f=env.frame
    points=env.state.points
    gram=[[Fraction(x) for x in row] for row in f.gram(points)]
    order=canonical_order(gram)
    def basis(chosen):
        depth=len(chosen)
        if depth==f.dimension:
            return chosen
        for i in order:
            for sign in (1,-1):
                if all(2*sign*s*gram[i][j]==f.twice_basis_gram[depth][k] for k,(j,s) in enumerate(chosen)):
                    result=basis([*chosen,(i,sign)])
                    if result is not None:
                        return result
        return None
    chosen=basis([]) if len(points)>=f.dimension else None
    if chosen is None:
        return root,dict(normalized=False,reason='no_spanning_basis_in_root')
    def project(v):
        dots=[Fraction(s*f.numerator(v,points[j]),f.det*v[0]*points[j][0]) for j,s in chosen]
        q=lcm(*(d.denominator for d in dots))
        return (q,*(int(d*q) for d in dots))
    selected=[project(v) for v in points]
    best=[project(v) for v in env.state.best]
    if any(v[0]>65536 for v in [*selected,*best]):
        return root,dict(normalized=False,reason='denominator_limit')
    assert f.gram(selected)==f.gram(points) and f.gram(best)==f.gram(env.state.best)
    row={**root,'points':sorted(selected),'best':sorted(best)}
    normalized=environment(row)
    assert normalized.problem.verify(normalized.best_solution())
    return row,dict(normalized=True,basis=[dict(column=points[i],sign=sign) for i,sign in chosen])


def build(cases_file,out):
    bank=json.loads(cases_file.read_text())
    unique={}
    reports={}
    paired=defaultdict(list)
    for case in bank['cases']:
        if case['root_id'] not in unique:
            start=time.monotonic()
            root,info=normalize(case['root'])
            unique[case['root_id']]=root
            reports[case['root_id']]={**info,'seconds':time.monotonic()-start,'mode':case['root_bucket']}
        root=unique[case['root_id']]
        item={**case,'root':root}
        paired[case['source_geometry'],case['repeat']].append(item)
    controls=[]
    for group in paired.values():
        assert len(group)==2 and group[0]['seed']==group[1]['seed']
        a,b=group
        same=(environment(a['root']).key()==environment(b['root']).key() and
              environment(a['root']).messages()==environment(b['root']).messages())
        for case in group:
            reports[case['root_id']]['same_prompt_and_state']=same
        if same:
            r=group[0]
            controls.append({**r,'id':digest([r['source_geometry'],r['seed'],r['root']]),
                'root_id':digest([r['source_geometry'],r['root']]),'original_cases':[c['id'] for c in group],
                'root_bucket':r['root_bucket'].replace('_native_','_canonical_').replace('_reflected_','_canonical_')})
    result=dict(source_sha256=file_digest(cases_file),search=bank['search'],cases=controls,roots=reports,
                distinct_presentations=len(unique),paired_controls=len(paired),identical_pairs=len(controls))
    atomic_json(out,result)
    print(dict(roots=len(unique),normalized=sum(r['normalized'] for r in reports.values()),identical_pairs=len(controls),
               pairs=len(paired),modes=dict(Counter(c['root_bucket'] for c in controls)),
               preprocessing_seconds=sum(r['seconds'] for r in reports.values())))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    build(args.cases,args.out)
