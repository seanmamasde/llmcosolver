"""Extend frozen training teachers with exactly replayed jam A -> jam B -> target paths."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil

import pynauty
from extremal.problems.equiangular_lines.extension import extensions, greedy_sizes
from extremal.sign_env import ADD, PLUS, MINUS, STOP
from llmcosolver.equiangular_jammed import REPAIR_PROMPT, environment, require_jammed, teacher_rows
from llmcosolver.equiangular_repair import trajectory, Unavailable
from llmcosolver.equiangular_sft import digest
from llmcosolver.geometry import seidel_graph, seidel_key
from prepare_jammed_data import root_row


def geometry(root):
    return json.dumps(root["parameters"]["alpha"],sort_keys=True).encode()+b"\0"+seidel_key(root["solution"]["seidel"])


def transport(source, destination, actions):
    """Transport a complete teacher through an exact signed permutation of its root."""
    a, b = source.state.matrix, destination.state.matrix
    if len(a) != len(b) or seidel_key(a) != seidel_key(b):
        raise ValueError("teacher bridge must reach the same geometry")
    n = len(a)
    mapping = dict(zip(pynauty.canon_label(seidel_graph(a)),pynauty.canon_label(seidel_graph(b)),strict=True))
    order = [mapping[i] for i in range(n)]
    signs = [1 if mapping[n+2*i] == n+2*order[i] else -1 for i in range(n)]
    if any(b[order[i]][order[j]] != a[i][j]*signs[i]*signs[j] for i in range(n) for j in range(n)):
        raise AssertionError("invalid signed permutation")
    result = []

    def apply(action):
        if not destination.is_legal(action):
            raise Unavailable
        result.append(destination.action_dict(action))
        if destination.step(action)[-1]["invalid_action"]:
            raise AssertionError("transported teacher is illegal")

    for action in actions:
        parsed = source.parse_action(action)
        if parsed is None or not source.is_legal(parsed):
            raise ValueError("invalid source teacher")
        old_size = len(source.state.matrix)
        source.step(parsed)
        if parsed == STOP:
            apply(STOP)
        elif parsed >= 4:
            removed = order.pop(parsed-4)
            signs.pop(parsed-4)
            apply(4+removed)
            order = [i-(i>removed) for i in order]
        elif len(source.state.matrix) > old_size:
            row = [0]*old_size
            for i,j in enumerate(order):
                row[j] = source.state.matrix[-1][i]*signs[i]
            orientation = row[0] if row else 1
            row = [v*orientation for v in row]
            apply(ADD)
            while destination.state.pending:
                apply(PLUS if row[len(destination.state.pending)] == 1 else MINUS)
            order.append(old_size)
            signs.append(orientation)
    if seidel_key(source.state.best) != seidel_key(destination.state.best):
        raise AssertionError("transport changed the target geometry")
    return result


def staged(value, seed):
    root = value["root"]
    n = len(root["solution"]["seidel"])
    record = dict(parameters=root["parameters"],solution=root["solution"],objective=n,
                  geometry_class=value["source_geometry"],global_status="verified_intermediate")
    rng = random.Random(seed)
    for attempt in range(8):
        try:
            bridge = trajectory(record,rng,max_points=96,retained_count=max(1,n-2-attempt%4))
            first = root_row(bridge[0])
            env = environment(first)
            require_jammed(env)
            actions = [r["action"] for r in bridge if r["kind"] != "STOP"]
            for action in actions:
                env.step(env.parse_action(action))
            require_jammed(env)
            boundary = len(actions)
            actions += transport(environment(root),env,value["actions"])
            if len(actions)>256:
                raise Unavailable
            return dict(id=digest([first,actions,value["id"]]),root=first,actions=actions,
                        target_size=value["target_size"],source_geometry=value["source_geometry"],
                        parent_trajectory=value["id"],intermediate_jam_step=boundary,
                        intermediate_size=n,removals=sum(a["action"]=="REMOVE" for a in actions))
        except Unavailable:
            continue
    return None


def validate(value):
    value = {**value,"root":{**value["root"],"prompt_version":REPAIR_PROMPT,"remaining":192,"decision_budget":256}}
    rows = teacher_rows(value["root"],value["actions"],value["target_size"])
    env = environment(value["root"])
    for action in value["actions"]:
        env.step(env.parse_action(action))
    turns = 192-env.state.remaining
    budgets = sorted({turns, min(192,turns+16),192})
    # Replay the tightest charged budget; larger budgets have identical legal transitions.
    tight = teacher_rows({**value["root"],"remaining":turns},value["actions"],value["target_size"])
    assert len(tight)==len(rows)<=256 and env.problem.verify(env.best_solution())
    anchors = [i for i,r in enumerate(rows) if r.get("continuation_checkpoint")]
    if "intermediate_jam_step" in value:
        i = value["intermediate_jam_step"]
        assert i in anchors and rows[i]["planning_context"]["best_size"] == value["intermediate_size"]
        assert value["root"]["initial_size"] < value["intermediate_size"] < value["target_size"]
    value.update(required_turns=turns,budget_variants=budgets,continuation_steps=anchors,
                 root_geometry_sha256=hashlib.sha256(geometry(value["root"])).hexdigest())
    return value


def build_one(item):
    value, seed = item
    try:
        original = validate(value)
        new = staged(value,seed)
        return original,validate(new) if new else None
    finally:
        extensions.cache_clear()
        greedy_sizes.cache_clear()


def read_rows(path):
    with gzip.open(path,"rt") as f:
        return [json.loads(line) for line in f]


def copy_evaluation(source, output, manifest, probes):
    """Keep validation fixed and include the entire pinned OOD bank without labels."""
    shutil.copy2(source/"validation_trajectories.jsonl.gz",output/"validation_trajectories.jsonl.gz")
    manifest["splits"]["validation"].pop("actions_sha256",None)
    manifest.pop("supervised_evaluation_splits",None)
    original={t["id"]:t for t in read_rows(source/"ood_trajectories.jsonl.gz")}
    ood={}
    for case in probes["cases"]:
        if case["cohort"]=="ood":
            ood[case["root_id"]]=original.get(case["root_id"],dict(id=case["root_id"],root=case["root"],
                source_geometry=case["source_geometry"],target_size=case["target_size"],actions=[],removals=None))
    path=output/"ood_trajectories.jsonl.gz"
    with gzip.open(path,"wt") as f:
        for t in ood.values():
            if t["actions"]:raise ValueError("OOD teachers are forbidden")
            f.write(json.dumps(t,separators=(",",":"))+"\n")
    manifest["splits"]["ood"]=dict(trajectories=len(ood),actions=0,source_geometries=len(ood),
        dimensions=dict(Counter(t["root"]["parameters"]["dimension"] for t in ood.values())),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest["teacher_storage"]="trajectory files; training prompt rows are produced by exact replay"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--probe-manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=16)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((args.source/"manifest.json").read_text())
    values=read_rows(args.source/"train_trajectories.jsonl.gz")
    heldout={geometry(t["root"]) for split in ("validation","ood")
             for t in read_rows(args.source/f"{split}_trajectories.jsonl.gz")}
    heldout.update(geometry(c["root"]) for c in json.loads(args.probe_manifest.read_text())["cases"] if c["cohort"]!="train")
    counts=Counter()
    result=[]
    seen=set()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(original,new) in enumerate(pool.map(build_one,((t,20261106+i) for i,t in enumerate(values)),chunksize=1),1):
            key=geometry(original["root"])
            if key in heldout:
                raise ValueError("existing training root overlaps held-out geometry")
            result.append(original)
            seen.add(key)
            if new:
                key=geometry(new["root"])
                if key in heldout or key in seen:
                    counts["excluded_geometric_overlap"]+=1
                else:
                    result.append(new)
                    seen.add(key)
                    counts[f"staged_d{new['root']['parameters']['dimension']}"]+=1
            else:
                counts["bridge_unavailable"]+=1
            if i%50==0:
                print(json.dumps(dict(processed=i,trajectories=len(result),counts=counts)),flush=True)
    # A later original root may coincide with an earlier generated root.
    originals={geometry(t["root"]) for t in values}
    result=[t for t in result if "parent_trajectory" not in t or geometry(t["root"]) not in originals]
    path=args.out/"train_trajectories.jsonl.gz"
    with gzip.open(path,"wt") as f:
        for t in result:
            f.write(json.dumps(t,separators=(",",":"))+"\n")
    copy_evaluation(args.source,args.out,manifest,json.loads(args.probe_manifest.read_text()))
    manifest.update(format="equiangular.repair-cycles.v2",prompt_version=REPAIR_PROMPT,
        parent_dataset=str(args.source),parent_manifest_sha256=hashlib.sha256((args.source/"manifest.json").read_bytes()).hexdigest(),
        teacher_policy="completed group misses known complete target; separate same-root CE",
        construction="verified jam A -> signed/permuted training jam B -> same training target",
        budget_policy="uniform per-root choice of exact required turns, required+16, or192",generation_counts=dict(counts))
    manifest["splits"]["train"]={"trajectories":len(result),"actions":sum(len(t["actions"]) for t in result),
        "dimensions":dict(Counter(t["root"]["parameters"]["dimension"] for t in result)),
        "source_geometries":len({t["source_geometry"] for t in result}),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    report=dict(all_roots_exact_jammed=True,all_action_hashes_match=True,all_teacher_paths_replayed=True,
        heldout_root_geometry_overlap=0,original_teachers=len(values),staged_teachers=sum("parent_trajectory" in t for t in result),
        staged_dimensions=dict(Counter(t["root"]["parameters"]["dimension"] for t in result if "parent_trajectory" in t)),
        max_decisions=max(len(t["actions"]) for t in result),max_required_turns=max(t["required_turns"] for t in result),
        counts=manifest["splits"])
    if not report["staged_teachers"] or 17 not in report["staged_dimensions"]:
        raise ValueError("staged data must include d17")
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (args.out/"validation_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
