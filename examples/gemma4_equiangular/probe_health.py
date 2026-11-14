"""Read-only progress and process activity for an allocated evaluation run."""

from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def load(path):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return {}


def progress(directory, metadata, now):
    cases=metadata["manifest"]["cases"]
    sizes={}
    for case in cases:
        try:sizes[case["id"]]=(directory/f"{case['id']}.jsonl.gz").stat()
        except FileNotFoundError:pass
    ranks=[]
    for rank in range(metadata["world_size"]):
        assigned=cases[rank::metadata["world_size"]]
        pending=next((c for c in assigned if c["id"] not in sizes),None)
        item=dict(rank=rank,traces_written=sum(c["id"] in sizes for c in assigned),planned=len(assigned),
            rank_results_saved=(directory/f"rank{rank}_results.json").exists(),
            active_case=None if pending is None else {k:pending[k] for k in ("id","cohort","dimension","initial_size")},
            minutes_since_last_trace=(now-max([metadata["created_at"],*[sizes[c["id"]].st_mtime for c in assigned if c["id"] in sizes]]))/60)
        item["case_phase"]="cases_finished" if pending is None else "searching"
        if pending:
            try:
                stat=(directory/f"{pending['id']}.jsonl.gz.pending").stat()
                item.update(case_phase="writing_trace",pending_trace_bytes=stat.st_size,pending_trace_age_seconds=now-stat.st_mtime)
            except FileNotFoundError:pass
        ranks.append(item)
    return dict(policy_round=metadata["policy_completed_round"],attempt=directory.name,
        elapsed_hours=(now-metadata["created_at"])/3600,traces_written=len(sizes),planned=len(cases),
        cohorts={s:dict(traces_written=sum(c["cohort"]==s and c["id"] in sizes for c in cases),planned=n)
                 for s,n in Counter(c["cohort"] for c in cases).items()},
        results_published=(directory/"results.json").exists(),ranks=ranks)


def processes(run,cfg):
    all_processes={};roots={}
    script=os.fsencode(cfg["runtime_entry"])
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():continue
        try:
            if path.stat().st_uid!=os.getuid():continue
            text=(path/"stat").read_text()
            fields=text[text.rfind(")")+2:].split()
            pid=int(path.name)
            all_processes[pid]=dict(parent=int(fields[1]),ticks=sum(int(fields[i]) for i in (11,12,13,14)),state=fields[0])
            if script not in (path/"cmdline").read_bytes().split(b"\0"):continue
            selected={}
            for part in (path/"environ").read_bytes().split(b"\0"):
                key,_,value=part.partition(b"=")
                if key in (b"RANK",b"EQL_RL_CONFIG"):selected[key]=value
            if selected.get(b"EQL_RL_CONFIG")==os.fsencode(run/"config.json") and b"RANK" in selected:
                roots[int(selected[b"RANK"])]=pid
        except (OSError,ValueError,IndexError):continue
    result={}
    for rank,pid in roots.items():
        family={pid}
        while True:
            expanded=family|{p for p,v in all_processes.items() if v["parent"] in family}
            if expanded==family:break
            family=expanded
        result[rank]=dict(pid=pid,state=all_processes[pid]["state"],processes=len(family),
            cpu_seconds=sum(all_processes[p]["ticks"] for p in family)/os.sysconf("SC_CLK_TCK"))
    return result


def health(run, *, sample_seconds=1):
    run=Path(run).resolve();cfg=load(run/"config.json")
    start=time.monotonic();before=processes(run,cfg)
    time.sleep(sample_seconds)
    after=processes(run,cfg);elapsed=time.monotonic()-start
    for rank,value in after.items():
        previous=before.get(rank)
        value["cpu_cores_active"]=(max(0,value["cpu_seconds"]-previous["cpu_seconds"])/elapsed
            if previous and previous["pid"]==value["pid"] else None)
    result=dict(host=socket.gethostname(),sampled_at=time.time(),time_iso=datetime.now().astimezone().isoformat(timespec="seconds"),run=str(run),workers=after,
        checkpoint=load(run/"checkpoint.json"),finished=load(run/"finished.json"),
        owner=load(run/"owner_node0.json"),failures=[p.name for p in run.glob("failure_*.json")])
    try:
        output=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw',
            '--format=csv,noheader,nounits'],text=True,timeout=10)
        result["gpus"]=[dict(index=int(i),utilization_percent=float(u),memory_mib=float(m),power_watts=float(p))
                        for i,u,m,p in csv.reader(output.splitlines())]
    except (OSError,subprocess.SubprocessError,ValueError) as error:
        result["gpu_query_error"]=str(error)
    manifests=sorted((run/"probes/traces").glob("round_*/*/metadata.json"),
        key=lambda p:(int(p.parent.parent.name.removeprefix('round_')),int(p.parent.name)))
    if manifests:
        path=manifests[-1]
        result["evaluation"]=progress(path.parent,load(path),result["sampled_at"])
        for row in result["evaluation"]["ranks"]:
            row["worker"]=after.get(row["rank"])
            phase=load(run/"workers"/f"rank{row['rank']}.json")
            if phase:row["worker_phase"]=phase
    return result
