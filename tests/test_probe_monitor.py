import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/"examples/gemma4_equiangular"))
from monitor_jammed_probes import failures, health_due, next_event, persistence, review, result_paths
from llmcosolver.search_probes import digest


def fixture(tmp_path):
    path=tmp_path/"probes/traces/round_000560/123/results.json"
    path.parent.mkdir(parents=True)
    case=dict(id="one",cohort="validation",seed=17,dimension=2,initial_size=2,target_size=3,
              global_optimum=3,root={"parameters":{"dimension":2,"alpha":"1/2"}})
    manifest={"cases":[case]}
    row={k:case[k] for k in ("id","cohort","seed","dimension","initial_size","target_size")}
    row.update(best_size=3,solution={"alpha":"1/2","seidel":[[0,-1,-1],[-1,0,-1],[-1,-1,0]]},
               global_optimum=3,complete=True,stop_reason="sampled_frontier_exhausted",calls=2,raw_proposals=16)
    result=dict(policy_completed_round=560,manifest_sha256=digest(manifest),adapter_sha256="same",evaluated_at=1,
                results=[row],metrics={"timing/search_probe_seconds":2})
    path.write_text(json.dumps(result))
    path.with_name("metadata.json").write_text(json.dumps(dict(manifest=manifest,adapter_sha256="same")))
    return path,result


def test_monitor_verifies_witness_and_flags_protocol_comparison(tmp_path):
    path,result=fixture(tmp_path)
    old={**result,"policy_completed_round":540,"manifest_sha256":"old",
         "results":[{**result["results"][0],"best_size":2}]}
    report=review(path,old)
    assert report["cohorts"]["validation"]["optimum_hits"]==1
    assert report["comparison"]["better"]==1 and report["comparison"]["protocol_changed"]
    assert report["exact_best_witnesses_verified"]==1
    assert result_paths(tmp_path,560)==[path] and result_paths(tmp_path,580)==[]
    result["results"][0]["solution"]["seidel"][0][1]=0
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError,match="invalid best witness"):
        review(path)


def test_monitor_does_not_double_report_an_archived_failure(tmp_path):
    path=tmp_path/"failure_rank0.json"
    path.write_text(json.dumps(dict(time=1,traceback="stack\nRuntimeError: timeout")))
    before=failures(tmp_path)
    archive=tmp_path/"attempts/2"
    archive.mkdir(parents=True)
    path.rename(archive/path.name)
    assert set(failures(tmp_path))==set(before)


def test_monitor_separates_local_repair_from_breakthrough(tmp_path):
    path,result=fixture(tmp_path)
    metadata=json.loads(path.with_name("metadata.json").read_text())
    for lower,expected in ((3,0),(2,1)):
        metadata["manifest"]["cases"][0].update(cohort="ood",global_lower=lower)
        result["results"][0].update(cohort="ood",global_lower=lower)
        result["manifest_sha256"]=digest(metadata["manifest"])
        path.write_text(json.dumps(result))
        path.with_name("metadata.json").write_text(json.dumps(metadata))
        report=review(path)
        assert report["cohorts"]["ood"]["repairs"]==1
        assert report["cohorts"]["ood"]["breakthroughs"]==expected
        assert report["ood_cases"][0]["breakthrough_threshold"]==lower+1


def test_persistence_requires_distinct_rounds_same_protocol_and_unmet_goal(tmp_path):
    _,result=fixture(tmp_path)
    row={**result["results"][0],"cohort":"ood","global_lower":3}
    result={**result,"results":[row]}
    history=[{**result,"policy_completed_round":r} for r in (520,540)]
    report=persistence(result,history)
    assert report["comparable_rounds"]==[520,540,560]
    assert report["flat_below_goal"][0]["goal"]==4
    assert not report["flat_below_goal"][0]["never_beats_root"]
    assert not persistence(result,[history[1],history[1]])["flat_below_goal"]
    assert not persistence({**result,"manifest_sha256":"new"},history)["flat_below_goal"]
    assert not persistence({**result,"results":[{**row,"global_lower":2}]},history)["flat_below_goal"]
    assert not persistence(result,[history[0],{**history[1],"results":[{**row,"complete":False}]}])["flat_below_goal"]


def test_notifier_delivers_queued_events_once_and_honors_stop(tmp_path,capsys):
    for i in (1,2):
        (tmp_path/f"event_{i}.json").write_text(json.dumps(dict(kind="probe_completed",round=i)))
    next_event(tmp_path)
    assert json.loads(capsys.readouterr().out)["round"]==1
    next_event(tmp_path)
    assert json.loads(capsys.readouterr().out)["round"]==2
    assert json.loads((tmp_path/"notification_cursor.json").read_text())["last_event"]=="event_2.json"
    (tmp_path/"STOP_PROBE_MONITOR").touch()
    next_event(tmp_path)
    assert json.loads(capsys.readouterr().out)["kind"]=="monitor_stopped_by_request"


def test_persistence_compares_scheduled_subsets_by_case_protocol(tmp_path):
    _,result=fixture(tmp_path)
    row={**result["results"][0],"cohort":"ood","global_lower":3,"protocol_sha256":"same-case-budget"}
    history=[{**result,"manifest_sha256":str(step),"policy_completed_round":step,"results":[row]} for step in (600,625)]
    current={**result,"manifest_sha256":"subset650","policy_completed_round":650,"results":[row]}
    report=persistence(current,history)
    assert report["flat_below_goal"][0]["rounds"]==[600,625,650]
    assert not persistence({**current,"results":[{**row,"protocol_sha256":"changed-budget"}]},history)["flat_below_goal"]


def test_notifier_reports_a_dead_collector(tmp_path,capsys):
    import socket
    (tmp_path/"state.json").write_text(json.dumps(dict(host=socket.gethostname(),pid=999999999,updated_at=0)))
    next_event(tmp_path)
    assert json.loads(capsys.readouterr().out)["kind"]=="monitor_collector_stopped"


def test_half_hour_health_cadence_survives_restart():
    assert health_due({},0,1800)
    assert not health_due({"last_health_at":10},1809,1800)
    assert health_due({"last_health_at":10},1810,1800)
    assert not health_due({},10000,0)


def test_progress_distinguishes_inflight_compression_from_published_trace(tmp_path):
    import time
    from probe_health import progress
    cases=[dict(id=str(i),cohort="ood",dimension=20,initial_size=90) for i in range(4)]
    meta=dict(manifest={"cases":cases},world_size=2,created_at=time.time()-100,policy_completed_round=600)
    (tmp_path/"0.jsonl.gz").write_bytes(b"complete")
    (tmp_path/"1.jsonl.gz.pending").write_bytes(b"partial")
    result=progress(tmp_path,meta,time.time())
    assert result["traces_written"]==1 and result["planned"]==4
    assert result["ranks"][0]["active_case"]["id"]=="2"
    assert result["ranks"][1]["case_phase"]=="writing_trace"
    assert result["ranks"][1]["pending_trace_bytes"]==7
    assert not result["results_published"]
    (tmp_path/"2.jsonl.gz").write_bytes(b"complete")
    (tmp_path/"rank0_results.json").write_text("{}")
    result=progress(tmp_path,meta,time.time())
    assert result["ranks"][0]["active_case"] is None
    assert result["ranks"][0]["rank_results_saved"]
