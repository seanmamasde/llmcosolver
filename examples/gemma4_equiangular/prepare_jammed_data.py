"""Create geometry-disjoint strict jammed train/validation and open-dimension OOD.

Reuse existing verified repair trajectories for d2-16; generate d17 teachers
from the frozen witnesses. OOD uses independently verified jammed paper starts
without supplying any teacher to evaluation.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import random

from extremal import load_witnesses
from extremal.problems.equiangular_lines.extension import extensions, greedy_sizes
from llmcosolver.equiangular_repair import trajectory, Unavailable
from llmcosolver.equiangular_jammed import JammedSignEnv, environment, require_jammed, teacher_rows
from llmcosolver.equiangular_sft import digest


def root_row(row):
    return {k:row[k] for k in ("parameters","solution")} | {
        "initial_size":len(row["solution"]["seidel"]),
        "horizon":192,"remaining":192,"max_points":96,"pending":[],"best_solution":row["solution"]}


def make_d17(item):
    record, split, seed = item
    rng=random.Random(seed)
    try:
        for attempt in range(24):
            retained=record["objective"]-rng.choice((2,3,4,5)) if attempt<12 else rng.randrange(25,45)
            try:
                rows=trajectory(record,rng,repair=True,retained_count=retained,max_points=96,env_factory=JammedSignEnv)
            except Unavailable:
                continue
            root=root_row(rows[0]);require_jammed(environment(root))
            return split, {"id":digest([root,record["geometry_class"]]),"root":root,
                           "actions":[r["action"] for r in rows],"target_size":record["objective"],
                           "source_geometry":record["geometry_class"],"removals":rows[0]["repair_removals"]}
        return split,None
    finally:
        extensions.cache_clear();greedy_sizes.cache_clear()


def validate_teacher(item):
    split,t=item
    rows=teacher_rows(t["root"],t["actions"],t["target_size"])
    if rows[0]["kind"]!="REMOVE":raise ValueError("strict jammed repair must start with REMOVE")
    for row in rows:
        row.update(split=split,trajectory_id=t["id"],source_geometry=t["source_geometry"],source_size=t["target_size"])
    extensions.cache_clear();greedy_sizes.cache_clear()
    return split,t,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-data",type=Path,required=True)
    parser.add_argument("--witnesses",type=Path,required=True)
    parser.add_argument("--open-witnesses",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    values={"train":[],"validation":[],"ood":[]}
    for split in ("train","validation"):
        with gzip.open(args.old_data/f"{split}_trajectories.jsonl.gz","rt") as f:
            for line in f:
                t=json.loads(line)
                if not t["removals"]:continue
                root=root_row(t["root"])
                values[split].append({"id":digest([root,t["root"]["source_geometry"]]),"root":root,"actions":t["actions"],
                                      "target_size":t["target_size"],"source_geometry":t["root"]["source_geometry"],"removals":t["removals"]})
    records=list(load_witnesses("equiangular_lines",args.witnesses,dimension_range=(17,17)))
    records.sort(key=lambda r:r["geometry_class"])
    random.Random(20261031).shuffle(records)
    heldout={r["geometry_class"] for r in records[:300]}
    # Every frozen d17 class has a deterministic assigned split; failed teacher
    # construction is recorded instead of replacing it with a nonjammed root.
    work=[(r,"validation" if r["geometry_class"] in heldout else "train",20261031+i) for i,r in enumerate(records)]
    unavailable=Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i,(split,value) in enumerate(pool.map(make_d17,work,chunksize=1),1):
            if value is None:unavailable[split]+=1
            else:values[split].append(value)
            if i%100==0:print(json.dumps({"d17_processed":i,"counts":{s:len(v) for s,v in values.items()}}),flush=True)
    for record in load_witnesses("equiangular_lines",args.open_witnesses,verify=True):
        if not record.get("jammed"):raise ValueError("open starting witness must be independently confirmed jammed")
        root={"parameters":{**record["parameters"],"alpha":record["solution"]["alpha"]},"solution":record["solution"],
              "initial_size":record["objective"],"horizon":192,"remaining":192,"max_points":96}
        env=environment(root);require_jammed(env)
        values["ood"].append({"id":digest(root),"root":root,"target_size":record["objective"]+1,
                              "source_geometry":record["geometry_class"],"actions":[],"removals":None,
                              "source_provenance":record.get("source_provenance",{})})
    if {t["root"]["parameters"]["dimension"] for t in values["ood"]}!={18,19,20}:raise ValueError("missing open dimensions")
    duplicates = {}
    for split, ts in values.items():
        unique = {}
        for t in ts:
            previous = unique.get(t["id"])
            if previous is not None and previous["root"] != t["root"]:
                raise ValueError("root ID collision")
            if previous is None or len(t["actions"]) < len(previous["actions"]):
                unique[t["id"]] = t
        duplicates[split] = len(ts)-len(unique)
        values[split] = list(unique.values())
    by_split={s:{t["source_geometry"] for t in ts} for s,ts in values.items()}
    if any(by_split[a]&by_split[b] for a,b in (("train","validation"),("train","ood"),("validation","ood"))):
        raise ValueError("source geometry split overlap")
    manifest={"format":"equiangular.strict-jammed.v1","max_points":96,"horizon":192,"grammar":"exact_sign_v2",
              "prompt_version":"lossless_sign_strings_v1","train_dimensions":[2,17],"validation_dimensions":[14,17],
              "ood_dimensions":[18,19,20],"root_policy":"all exact strict jammed at initial incumbent",
              "teacher_policy":"same-root verified improvement after policy fails","source":str(args.witnesses),
              "source_sha256":hashlib.sha256(args.witnesses.read_bytes()).hexdigest(),"d17_unavailable":dict(unavailable),
              "duplicate_roots_removed":duplicates,"splits":{}}
    for split,ts in values.items():
        path=args.out/f"{split}_trajectories.jsonl.gz"
        with gzip.open(path,"wt") as f:
            for t in ts:f.write(json.dumps(t,separators=(",",":"))+"\n")
        actions=0
        if split!="ood":
            with gzip.open(args.out/f"{split}.jsonl.gz","wt") as f,ProcessPoolExecutor(args.workers) as pool:
                for _,t,rows in pool.map(validate_teacher,((split,t) for t in ts),chunksize=1):
                    for row in rows:f.write(json.dumps(row,separators=(",",":"))+"\n")
                    actions+=len(rows)
        manifest["splits"][split]={"trajectories":len(ts),"actions":actions,"dimensions":dict(Counter(t["root"]["parameters"]["dimension"] for t in ts)),
                                  "source_geometries":len(by_split[split]),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        print(json.dumps({"split":split,**manifest["splits"][split]}),flush=True)
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (args.out/"validation_report.json").write_text(json.dumps({"all_roots_exact_jammed":True,"all_teacher_paths_replayed":True,
                                                              "heldout_source_geometry_overlap":0,"counts":manifest["splits"]},indent=2)+"\n")


if __name__=="__main__":main()
