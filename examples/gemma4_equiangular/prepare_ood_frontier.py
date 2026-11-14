"""Exact delete/extend clique search for additional high-cardinality OOD starts.

Every accepted witness is independently verified and geometrically deduplicated.
The bounded neighborhood search is not a proof of global optimality.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from extremal import get_problem
from extremal.problems.equiangular_lines.extension import compatibility, extensions, greedy_sizes
from llmcosolver.geometry import seidel_key
from llmcosolver.supervised_sft import atomic_json

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"solvers"))
from clique import CliqueSolver, Stopped


def extend_clique(base, ext, vertices):
    """Full-rank extension vectors have exact pairwise products in the old basis."""
    matrix=tuple(map(tuple,base))
    for k,v in enumerate(vertices):
        row=list(map(int,ext.rows[v]))
        a=ext.rows[v,list(ext.basis)]
        for u in vertices[:k]:
            b=ext.rows[u,list(ext.basis)]
            product=sum(int(a[i])*int(ext.adjugate[i,j])*int(b[j])
                        for i in range(ext.rank) for j in range(ext.rank))
            if abs(product)!=ext.det:raise ValueError("not an exact compatible clique")
            row.append(1 if product>0 else -1)
        matrix=tuple(old+(x,) for old,x in zip(matrix,row,strict=True))+(tuple(row)+(0,),)
    return matrix


def solve_neighborhood(matrix, dimension, removed, *, max_nodes=50000):
    keep=[i for i in range(len(matrix)) if i not in set(removed)]
    base=tuple(tuple(matrix[i][j] for j in keep) for i in keep)
    ext=extensions(base,Fraction(1,5),dimension)
    if ext.rank!=dimension or len(ext.rows)>2048 or not len(ext.rows):return []
    graph=compatibility(base,Fraction(1,5),dimension)
    adjacency=[sum(1<<int(j) for j in np.flatnonzero(row)) for row in graph]
    solver=CliqueSolver(adjacency,max_nodes=max_nodes)
    try:
        best=solver.maximum()
    except Stopped:
        best=solver.best
    if not best:return []
    candidates=[best]
    # Enumerate alternate maximum cliques as well as the restoring construction.
    enumerator=CliqueSolver(adjacency,max_nodes=max_nodes)
    try:
        for clique in enumerator.enumerate(len(best)):
            candidates.append(clique)
            if len(candidates)>=64:break
    except Stopped:
        pass
    return [extend_clique(base,ext,c) for c in candidates]


def worker(task):
    seeds,dimension,index,seconds,out=task
    out=Path(out)
    rng=random.Random(20261110+dimension*1009+index)
    problem=get_problem("equiangular_lines",dimension=dimension,alpha="1/5")
    lower=problem.global_reference.lower
    known={seidel_key(s["solution"]["seidel"]) for s in seeds}
    parents=[tuple(map(tuple,s["solution"]["seidel"])) for s in seeds if len(s["solution"]["seidel"])>=lower]
    if not parents:raise ValueError("missing current-best seed")
    found={}
    started=time.monotonic()
    attempts=0
    path=out/f"d{dimension}_worker{index}.jsonl"
    with path.open("x") as handle:
        while time.monotonic()-started<seconds:
            parent=rng.choice(parents)
            count=(2,3,4,6,8,10,12)[attempts%7]
            removed=sorted(rng.sample(range(len(parent)),count))
            for matrix in solve_neighborhood(parent,dimension,removed):
                if len(matrix)<lower-2:continue
                key=seidel_key(matrix)
                if key in known or key in found:continue
                solution=dict(seidel=[list(r) for r in matrix],alpha="1/5")
                if not problem.verify(solution):raise AssertionError("solver produced invalid witness")
                ext=extensions(matrix,Fraction(1,5),dimension)
                if len(ext.rows) or ext.rank!=dimension:continue
                record=dict(dimension=dimension,size=len(matrix),rank=ext.rank,geometry_id=hashlib.sha256(key).hexdigest(),
                    solution=solution,legal_extensions=0,exact=True,solver="exact_delete_extend_maximum_clique",
                    parent_geometry=hashlib.sha256(seidel_key(parent)).hexdigest(),removed_ids=removed,
                    published_lower_bound=lower,breakthrough=len(matrix)>lower,worker=index,iteration=attempts)
                found[key]=record
                handle.write(json.dumps(record,separators=(",",":"))+"\n")
                handle.flush()
                if len(matrix)>=lower and len(parents)<128:parents.append(matrix)
            attempts+=1
            if attempts%20==0:
                atomic_json(out/f"d{dimension}_worker{index}.json",dict(iterations=attempts,found=len(found),
                    best=max([lower,*[r["size"] for r in found.values()]]),seconds=time.monotonic()-started))
            extensions.cache_clear();greedy_sizes.cache_clear()
    report=dict(dimension=dimension,worker=index,iterations=attempts,found=len(found),seconds=time.monotonic()-started)
    atomic_json(out/f"d{dimension}_worker{index}.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seconds",type=int,default=2700)
    parser.add_argument("--workers-per-dimension",type=int,default=4)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(args.manifest.read_text())
    results=json.loads(args.results.read_text())
    seeds={d:{} for d in (18,19,20)}
    for c in manifest["cases"]:
        if c["cohort"]=="ood":
            key=seidel_key(c["root"]["solution"]["seidel"])
            seeds[c["dimension"]][key]=dict(solution=c["root"]["solution"],source="fixed_ood_root",root_id=c["root_id"])
    for r in results["results"]:
        if r["cohort"]=="ood" and "solution" in r:
            p=get_problem("equiangular_lines",dimension=r["dimension"],alpha="1/5")
            if not p.verify(r["solution"]):raise ValueError("invalid policy-produced seed")
            key=seidel_key(r["solution"]["seidel"])
            seeds[r["dimension"]].setdefault(key,dict(solution=r["solution"],source="policy_best",case_id=r["id"],
                policy_round=results["policy_completed_round"]))
    atomic_json(args.out/"seeds.json",{str(d):list(v.values()) for d,v in seeds.items()})
    tasks=[(list(seeds[d].values()),d,i,args.seconds,str(args.out)) for d in seeds for i in range(args.workers_per_dimension)]
    with ProcessPoolExecutor(len(tasks)) as pool:
        reports=list(pool.map(worker,tasks))
    unique={}
    for path in sorted(args.out.glob("*_worker*.jsonl")):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            key=(row["dimension"],seidel_key(row["solution"]["seidel"]))
            unique.setdefault(key,row)
    with (args.out/"new_starts.jsonl").open("w") as f:
        for row in sorted(unique.values(),key=lambda r:(r["dimension"],-r["size"],r["geometry_id"])):
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    report=dict(workers=reports,distinct_new=len(unique),counts={str(d):{} for d in seeds},
        all_witnesses_exact=True,all_roots_full_rank_jammed=True,geometric_deduplication="signed_permutation",
        scope="bounded deletion neighborhoods; no global optimality claim",training_labels=False)
    for row in unique.values():
        counts=report["counts"][str(row["dimension"])]
        counts[str(row["size"])]=counts.get(str(row["size"]),0)+1
    atomic_json(args.out/"report.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
