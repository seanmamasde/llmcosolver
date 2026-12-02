"""Review every immutable probe result and return the next completion or health event."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import socket
import shlex
import subprocess
import time

from extremal import get_problem
from llmcosolver.search_probes import digest
from llmcosolver.supervised_sft import atomic_json
from probe_health import health


def load(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def result_paths(run, since):
    return sorted((p for p in (run/"probes/traces").glob("round_*/*/results.json")
                  if int(p.parent.parent.name.removeprefix("round_")) >= since),
                  key=lambda p:(int(p.parent.parent.name.removeprefix("round_")),int(p.parent.name)))


def persistence(result, history):
    """Flat cardinality across three distinct checkpoints is a diagnostic, not impossibility."""
    rounds={r["policy_completed_round"]:r for r in [*history,result]
            if r["policy_completed_round"]<=result["policy_completed_round"]}
    tables=[(step,value["manifest_sha256"],{r["id"]:r for r in value["results"]}) for step,value in sorted(rounds.items())]
    stalled=[];comparable=set()
    for row in result["results"]:
        target=row.get("global_lower",0)+1 if row["cohort"].startswith("ood") else row.get("global_optimum") or row["target_size"]
        protocol=row.get("protocol_sha256",result["manifest_sha256"])
        matched=[(step,table[row["id"]]) for step,manifest,table in tables if row["id"] in table and
                 table[row["id"]].get("protocol_sha256",manifest)==protocol][-3:]
        comparable.update(step for step,_ in matched)
        steps=[step for step,_ in matched];matched=[r for _,r in matched]
        if len(matched)==3:
            if (all(r.get("complete") and r.get("seed")==row["seed"] and "best_size" in r for r in matched)
                    and len({r["best_size"] for r in matched})==1 and row["best_size"]<target):
                stalled.append(dict(id=row["id"],cohort=row["cohort"],dimension=row["dimension"],seed=row["seed"],
                    initial_size=row["initial_size"],best_size=row["best_size"],goal=target,rounds=steps,
                    never_beats_root=all(r["best_size"]==r["initial_size"] for r in matched),
                    calls=[r["calls"] for r in matched],stop_reasons=[r["stop_reason"] for r in matched]))
    return dict(comparable_rounds=sorted(comparable),flat_below_goal=stalled,
                counts=dict(Counter(f"{r['cohort']}_d{r['dimension']}" for r in stalled)))


def recent_history(run,path):
    found={}
    for p in reversed(result_paths(run,0)):
        if p==path:continue
        step=int(p.parent.parent.name.removeprefix("round_"))
        if step>=int(path.parent.parent.name.removeprefix("round_")) or step in found:continue
        value=load(p)
        found[step]={**value,"results":[{k:v for k,v in r.items() if k!="solution"} for r in value["results"]]}
        if len(found)==12:break
    return list(found.values())


def review(path, previous=None, *, history=()):
    result=load(path)
    metadata=load(path.with_name("metadata.json"))
    manifest=metadata["manifest"]
    cases={c["id"]:c for c in manifest["cases"]}
    rows=result["results"]
    if digest(manifest)!=result["manifest_sha256"] or len(rows)!=len(cases) or {r["id"] for r in rows}!=set(cases):
        raise ValueError("probe manifest or case coverage differs")
    if result["adapter_sha256"]!=metadata["adapter_sha256"]:
        raise ValueError("probe adapter differs from its trace archive")
    for row in rows:
        case=cases[row["id"]]
        if any(row[k]!=case[k] for k in ("seed","dimension","cohort","initial_size","target_size")):
            raise ValueError("probe identity or target changed")
        if any(row.get(k)!=case.get(k) for k in ("global_lower","global_upper","global_optimum","fixed_angle_upper")):
            raise ValueError("probe reference bounds changed")
        if "best_size" in row:
            problem=get_problem("equiangular_lines",**case["root"]["parameters"])
            if (not problem.verify(row["solution"]) or problem.objective(row["solution"])!=row["best_size"]
                    or row["best_size"]<case["initial_size"]):
                raise ValueError(f"invalid best witness: {row['id']}")
    report=dict(kind="probe_completed",round=result["policy_completed_round"],attempt=path.parent.name,
        result_path=str(path),manifest_sha256=result["manifest_sha256"],adapter_sha256=result["adapter_sha256"],
        evaluated_at=result["evaluated_at"],exact_best_witnesses_verified=sum("best_size" in r for r in rows),
        all_cases_complete=all(r["complete"] for r in rows),
        cohorts={},ood_cases=[],stop_reasons=dict(Counter(r["stop_reason"] for r in rows)),
        calls=sum(r.get("calls",0) for r in rows),raw_proposals=sum(r.get("raw_proposals",0) for r in rows),
        seconds=result["metrics"].get("timing/search_probe_seconds"))
    for cohort in sorted({r["cohort"] for r in rows}):
        selected=[r for r in rows if r["cohort"]==cohort]
        observed=[r for r in selected if "best_size" in r]
        exact=[r for r in observed if r.get("global_optimum") is not None]
        report["cohorts"][cohort]=dict(planned=len(selected),completed=sum(r["complete"] for r in selected),
            observed=len(observed),repairs=sum(r["best_size"]>r["initial_size"] for r in observed),
            optimum_hits=sum(r["best_size"]>=r["global_optimum"] for r in exact),optimum_cases=len(exact),
            total_line_gain=sum(r["best_size"]-r["initial_size"] for r in observed))
        for key in ("mean_gain_at_1024_calls","remove_fraction_at_non_root_jams","stop_fraction_at_non_root_jams",
                    "remove_fraction_at_incumbent_jams","stop_fraction_at_incumbent_jams","no_progress_return_edges_per_case"):
            name=f"probe_{cohort}_fixed/{key}"
            if name in result["metrics"]:report["cohorts"][cohort][key]=result["metrics"][name]
        if cohort.startswith("ood"):
            report["cohorts"][cohort]["breakthroughs"]=sum(r["best_size"]>r["global_lower"] for r in observed)
            report["cohorts"][cohort]["initial_breakthroughs"]=sum(r["initial_size"]>r["global_lower"] for r in observed)
            report["cohorts"][cohort]["policy_new_breakthroughs"]=sum(r["best_size"]>max(r["initial_size"],r["global_lower"]) for r in observed)
            report["cohorts"][cohort]["best_by_dimension"]={str(d):max(r["best_size"] for r in observed if r["dimension"]==d)
                for d in sorted({r["dimension"] for r in observed})}
            report["ood_cases"].extend([{k:r[k] for k in ("id","cohort","dimension","seed","initial_size","best_size","calls","stop_reason")}
                | dict(breakthrough_threshold=r["global_lower"]+1,breakthrough=r["best_size"]>r["global_lower"])
                for r in observed])
    if previous:
        old={r["id"]:r for r in previous["results"] if "best_size" in r}
        paired=[(r,old[r["id"]]) for r in rows if "best_size" in r and r["id"] in old and
                all(r[k]==old[r["id"]][k] for k in ("seed","dimension","initial_size"))]
        report["comparison"]=dict(previous_round=previous["policy_completed_round"],matched_cases=len(paired),
            protocol_changed=previous["manifest_sha256"]!=result["manifest_sha256"],
            better=sum(a["best_size"]>b["best_size"] for a,b in paired),
            worse=sum(a["best_size"]<b["best_size"] for a,b in paired),
            unchanged=sum(a["best_size"]==b["best_size"] for a,b in paired),
            total_line_gain_change=sum(a["best_size"]-b["best_size"] for a,b in paired))
    report["persistence"]=persistence(result,history)
    return report


def failures(run):
    found={}
    for path in [*run.glob("failure_*.json"),*(run/"attempts").glob("*/failure_*.json")]:
        value=load(path)
        if value:
            found[digest(value)]=dict(path=str(path),time=value.get("time",value.get("updated_at",0)),
                error=value.get("traceback",value.get("reason",str(value))).splitlines()[-1])
    return found


def snapshot(run, since):
    checkpoint=load(run/"checkpoint.json")
    paths=sorted((run/"probes/traces").glob("round_*/*/metadata.json"))
    paths=[p for p in paths if int(p.parent.parent.name.removeprefix("round_"))>=since][-4:]
    attempts=[]
    for path in paths:
        meta=load(path)
        if not meta:continue
        ids={c["id"] for c in meta["manifest"]["cases"]}
        attempts.append(dict(round=meta["policy_completed_round"],attempt=path.parent.name,
            expected_cases=len(ids),case_traces_written=sum((path.parent/f"{i}.jsonl.gz").exists() for i in ids),
            result_published=path.with_name("results.json").exists()))
    return dict(checkpoint=checkpoint,attempts=attempts,pipeline=load(run.parent/"pipeline_state.json"),
                finished=load(run/"finished.json"),hourly_monitor_off=(run.parent/"STOP_MONITOR").exists())


def next_event(out):
    """Notify the agent without stopping the independent report collector."""
    with (out/"notification.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cursor=load(out/"notification_cursor.json").get("last_event","")
        while True:
            if (out/"STOP_PROBE_MONITOR").exists():
                print(json.dumps(dict(kind="monitor_stopped_by_request")),flush=True)
                return
            paths=sorted(p for p in out.glob("event_*.json") if p.name>cursor)
            if paths:
                path=paths[0]
                event=load(path)
                atomic_json(out/"notification_cursor.json",dict(last_event=path.name,delivered_at=time.time()))
                print(json.dumps(event,indent=2),flush=True)
                return
            state=load(out/"state.json")
            if state.get("host")==socket.gethostname() and state.get("pid"):
                try:
                    command=(Path("/proc")/str(state["pid"])/"cmdline").read_bytes()
                    alive=b"monitor_jammed_probes.py" in command and b"--follow" in command
                except OSError:
                    alive=False
                if not alive and time.time()-state.get("updated_at",0)>60:
                    print(json.dumps(dict(kind="monitor_collector_stopped",state=state)),flush=True)
                    return
            time.sleep(15)


def health_due(state,now,interval):
    previous=state.get("last_health_at")
    return interval>0 and (previous is None or now>=previous+interval)


def remote_health(run):
    cfg=load(run/"config.json")
    host=cfg["nodes"][0]["compute_host"]
    if host==socket.gethostname():return health(run)
    command=shlex.join(['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1',
        f"PYTHONPATH={cfg['project_root']}:{cfg['math_root']}",cfg['host_python'],str(Path(__file__).resolve()),
        '--run',str(run),'--since-round','560','--health-once'])
    try:
        value=subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','--',host,command],
                                      text=True,stderr=subprocess.PIPE,timeout=25)
        return json.loads(value)
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        return dict(run=str(run),host=host,error=str(error))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--since-round",type=int,required=True)
    parser.add_argument("--snapshot",action="store_true")
    parser.add_argument("--follow",action="store_true")
    parser.add_argument("--wait",action="store_true")
    parser.add_argument("--report-every",type=int,default=0)
    parser.add_argument("--control-run",type=Path,action="append",default=[])
    parser.add_argument("--health-once",action="store_true")
    args=parser.parse_args()
    run=args.run.resolve()
    cfg=load(run/"config.json")
    cgroup=Path("/proc/self/cgroup").read_text()
    if not any(n["compute_host"]==socket.gethostname() and
               any(f"job_{n['jobid']}" in line.split("/") for line in cgroup.splitlines()) for n in cfg["nodes"]):
        raise RuntimeError("probe monitoring must run in the active compute allocation")
    out=run.parent/"probe_monitor"
    if args.report_every<0:raise ValueError("nonnegative health-report interval required")
    if args.health_once:
        print(json.dumps(health(run),indent=2),flush=True)
        return
    out.mkdir(exist_ok=True)
    if args.wait:
        next_event(out)
        return
    with (out/"owner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=load(out/"state.json")
        current=snapshot(run,args.since_round)
        known=failures(run)
        if not state:
            previous=result_paths(run,0)
            previous=[p for p in previous if int(p.parent.parent.name.removeprefix("round_"))<args.since_round]
            state=dict(since_round=args.since_round,seen_failures=list(known),reported=[],
                last_result=str(previous[-1]) if previous else None,pipeline_attempt=current["pipeline"].get("started_at"))
        if state["since_round"]!=args.since_round:
            raise ValueError("monitor start round differs from its saved cursor")
        state.update(pid=os.getpid(),host=socket.gethostname(),status="snapshot" if args.snapshot else "waiting",updated_at=time.time(),
                     report_interval_seconds=args.report_every)
        atomic_json(out/"state.json",state)
        atomic_json(out/"status.json",current)
        if args.snapshot:
            print(json.dumps(dict(kind="snapshot",**current,last_failure=max(known.values(),key=lambda v:v["time"],default=None)),indent=2),flush=True)
            return
        while True:
            current=snapshot(run,args.since_round)
            atomic_json(out/"status.json",current)
            event=dict(kind="monitor_stopped_by_request") if (out/"STOP_PROBE_MONITOR").exists() else None
            for path in ([] if event else result_paths(run,args.since_round)):
                if str(path) in state["reported"]:continue
                try:
                    event=review(path,load(Path(state["last_result"])) if state["last_result"] else None,
                                 history=recent_history(run,path))
                except (ValueError,KeyError) as error:
                    event=dict(kind="probe_validation_failed",result_path=str(path),error=str(error))
                state["reported"].append(str(path))
                if event["kind"]=="probe_completed":state["last_result"]=str(path)
                break
            known=failures(run)
            fresh={k:v for k,v in known.items() if k not in state["seen_failures"]}
            if event is None and fresh:
                event=dict(kind="probe_failure",failures=list(fresh.values()),**current)
                state["seen_failures"].extend(fresh)
            attempt=current["pipeline"].get("started_at")
            if event is None and attempt!=state["pipeline_attempt"]:
                event=dict(kind="pipeline_restart",**current)
                state["pipeline_attempt"]=attempt
            if event is None and current["finished"]:
                event=dict(kind="training_stopped",**current)
            if event is None and current["pipeline"].get("status")=="blocked":
                event=dict(kind="pipeline_blocked",**current)
            if event is None and time.time()>=cfg["deadline"]-60:
                event=dict(kind="allocation_ending",**current)
            if event is None and health_due(state,time.time(),args.report_every):
                event=dict(kind="periodic_health",main=health(run),controls=[remote_health(p.resolve()) for p in args.control_run])
                previous=state.get("last_health_progress",{})
                evaluation=event["main"].get("evaluation",{})
                if evaluation and previous.get("attempt")==evaluation.get("attempt"):
                    evaluation["new_traces_since_previous_report"]=evaluation["traces_written"]-previous["traces_written"]
                state["last_health_at"]=time.time()
                state["last_health_progress"]={k:evaluation[k] for k in ("attempt","traces_written") if k in evaluation}
                atomic_json(out/"health_latest.json",event)
            if event is not None:
                event.update(observed_at=time.time(),monitor_directory=str(out))
                name=f"event_{time.time_ns()}.json"
                atomic_json(out/name,event)
                atomic_json(out/"latest.json",event)
                state.update(status="event_ready",updated_at=time.time(),last_event=name)
                atomic_json(out/"state.json",state)
                print(json.dumps(event,indent=2),flush=True)
                if not args.follow or event["kind"] in ("monitor_stopped_by_request","training_stopped","allocation_ending","pipeline_blocked"):
                    return
            state.update(status="waiting",updated_at=time.time())
            atomic_json(out/"state.json",state)
            time.sleep(30)


if __name__=="__main__":main()
