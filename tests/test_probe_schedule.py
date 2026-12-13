from dataclasses import asdict
from pathlib import Path
import sys

import pytest

from llmcosolver.api import SearchConfig
from llmcosolver.search_probes import aggregate_probes, due_cohorts, probe_due, scheduled_manifest, run_local_probes, digest

sys.path.insert(0,str(Path(__file__).parents[1]/"examples/gemma4_equiangular"))
from train_jammed import round_admission_seconds


OPTIONS=dict(interval=25,start_round=600,cohort_intervals={"train":100,"validation":100,"ood":25,"ood_frontier":25},max_seconds=None)


def test_requested_schedule_and_subset_identity():
    manifest=dict(cases=[dict(id=s,root_id=s,cohort=s) for s in OPTIONS["cohort_intervals"]],search={})
    for step in (0,575,599,601,620,699):
        assert not probe_due(step,OPTIONS)
        assert not due_cohorts(step,OPTIONS)
    for step in (600,700,800):
        assert probe_due(step,OPTIONS)
        assert scheduled_manifest(manifest,OPTIONS,step) is manifest
    for step in (625,650,675,725):
        selected=scheduled_manifest(manifest,OPTIONS,step)
        assert {c["cohort"] for c in selected["cases"]}=={"ood","ood_frontier"}
        assert selected["parent_manifest_sha256"]==digest(manifest)
        assert selected["cases"]==manifest["cases"][2:]
    with pytest.raises(ValueError,match="no probe cohort"):
        scheduled_manifest(manifest,OPTIONS,599)
    with pytest.raises(ValueError,match="positive"):
        due_cohorts(600,{**OPTIONS,"cohort_intervals":{"ood":0}})
    cfg=dict(probe=OPTIONS,round_admission_seconds=1200,probe_admission_seconds=54000)
    assert round_admission_seconds(cfg,600,parent_round=599)==55200
    assert round_admission_seconds(cfg,625,parent_round=599)==55200
    assert round_admission_seconds(cfg,601,parent_round=599)==1200
    assert round_admission_seconds({**cfg,"ood_probe_admission_seconds":43200},625,parent_round=599)==44400
    assert round_admission_seconds({**cfg,"ood_probe_admission_seconds":43200},700,parent_round=599)==55200


def test_frontier_rotation_preserves_fixed_ood_and_repeats():
    fixed=[dict(id="fixed",root_id="fixed",cohort="ood")]
    rotating=[dict(id=f"slot{s}-{repeat}",root_id=f"slot{s}",cohort="ood_frontier",rotation_slot=s)
              for s in range(4) for repeat in range(2)]
    common=[dict(id="common",root_id="common",cohort="ood_frontier",rotation_slot=None)]
    master=dict(cases=fixed+rotating+common,rotation_cycle=4,search={})
    for step in (600,625,650,675,700):
        result=scheduled_manifest(master,OPTIONS,step)
        slot=((step-600)//25)%4
        assert result["rotation_slot"]==slot
        assert result["cases"]==fixed+[r for r in rotating if r["rotation_slot"]==slot]+common
        assert result["parent_manifest_sha256"]==digest(master)


def test_all_cohorts_every100_preserves_round700_and_advances_frontier():
    options={**OPTIONS,"interval":100,"start_round":700,
             "cohort_intervals":{s:100 for s in OPTIONS["cohort_intervals"]}}
    fixed=[dict(id=s,root_id=s,cohort=s) for s in ("train","validation","ood")]
    rotating=[dict(id=f"slot{s}",root_id=f"slot{s}",cohort="ood_frontier",rotation_slot=s) for s in range(4)]
    master=dict(cases=fixed+rotating,rotation_cycle=4,search={})
    assert [r for r in range(677,1001) if probe_due(r,options)]==[700,800,900,1000]
    assert scheduled_manifest(master,options,700)==scheduled_manifest(master,OPTIONS,700)
    for slot,step in enumerate((700,800,900,1000)):
        selected=scheduled_manifest(master,options,step)
        assert selected["rotation_slot"]==slot and selected["cases"]==fixed+[rotating[slot]]
        assert {c["cohort"] for c in selected["cases"]}==set(options["cohort_intervals"])
    cfg=dict(probe=options,round_admission_seconds=1200,probe_admission_seconds=54000)
    assert round_admission_seconds(cfg,700)==55200
    assert round_admission_seconds(cfg,725)==1200


def test_cohort_budgets_and_case_protocol_survive_subset_selection():
    torch=pytest.importorskip("torch")
    from test_search_evidence import FreeDecisions,MajorityPolicy
    cfg=asdict(SearchConfig(horizon=10,lookahead=1,children=2,overgenerate=1,expansions=2,resamples=1,force_kinds=()))
    cases=[dict(id=s,cohort=s,root={},dimension=2,angle="1/2",root_bucket="fixture",initial_size=0,
                target_size=3,target_kind="verified_witness",seed=17) for s in ("train","ood")]
    manifest=dict(cases=cases,search=cfg,search_by_cohort={"ood":{**cfg,"expansions":6}})
    rows=run_local_probes(torch.nn.Linear(1,1),MajorityPolicy(),manifest,lambda _:FreeDecisions())
    assert [r["calls"] for r in rows]==[2,6]
    assert [r["call_budget"] for r in rows]==[2,6]
    assert rows[1]["best_size_by_calls"]["2"]==0 and rows[1]["best_size"]==3
    subset=scheduled_manifest(manifest,OPTIONS,625)
    alone=run_local_probes(torch.nn.Linear(1,1),MajorityPolicy(),subset,lambda _:FreeDecisions())
    assert alone[0]["protocol_sha256"]==rows[1]["protocol_sha256"]


def test_stronger_solver_start_is_not_counted_as_policy_improvement():
    row=dict(id="solver",cohort="ood_frontier",dimension=18,initial_size=58,best_size=58,target_size=59,
             global_lower=57,complete=True,stop_reason="sampled_frontier_exhausted",calls=2,
             best_path_synthetic_edges=0,target_kind="improve_jammed_root")
    metrics=aggregate_probes({"cases":[{"id":"solver"}]},[row],600)
    prefix="probe_ood_frontier_fixed/"
    assert metrics[prefix+"published_lower_bound_improvements"]==1
    assert metrics[prefix+"initial_published_lower_bound_improvements"]==1
    assert metrics[prefix+"policy_new_lower_bound_improvements"]==0
    assert metrics[prefix+"mean_gain"]==0


def test_frontier_revision_rechecks_new_witnesses_and_distinct_seeds():
    import copy
    from types import SimpleNamespace
    from extremal import get_problem
    from llmcosolver.equiangular_jammed import REPAIR_PROMPT
    from jammed_probe_revision import revision_manifest
    p=get_problem("equiangular_lines",dimension=18,alpha="1/5")
    solution=dict(alpha="1/5",seidel=[[0 if i==j else 1 for j in range(18)] for i in range(18)])
    root=dict(parameters=p.parameters(),solution=solution,max_points=96,horizon=192,remaining=192,
              initial_size=18,prompt_version=REPAIR_PROMPT)
    previous=dict(cases=[],data_identity={},search=asdict(SearchConfig(force_kinds=(),repair_planning=True)),
                  unique_roots_per_cohort={"train":0,"validation":0,"ood":0})
    cases=[dict(id=str(i),root_id="new",root=copy.deepcopy(root),cohort="ood_frontier",dimension=18,
        initial_size=18,target_size=19,target_kind="improve_jammed_root",global_optimum=None,
        global_lower=p.global_reference.lower,global_upper=p.global_reference.upper,
        fixed_angle_upper=p.reference.upper,angle=p.alpha_spec,seed=i) for i in (1,2)]
    options={**OPTIONS,"repeats":2,"retain_traces":True,"roots_per_split":{"train":0,"validation":0,"ood":0,"ood_frontier":1}}
    manifest={**previous,"cases":cases,"unique_roots_per_cohort":options["roots_per_split"],
              "search_by_cohort":{s:previous["search"] for s in ("ood","ood_frontier")}}
    revision=dict(format="jammed-probe-revision.v4",previous_manifest=previous,manifest=manifest,
                  previous_evaluation_state={"manifest_sha256":digest(previous)})
    assert revision_manifest(SimpleNamespace(identity={}),{"probe":options},revision)==manifest
    bad=copy.deepcopy(revision);bad["manifest"]["cases"][1]["seed"]=1
    with pytest.raises(ValueError,match="distinct repeat seeds"):
        revision_manifest(SimpleNamespace(identity={}),{"probe":options},bad)
    bad=copy.deepcopy(revision);bad["manifest"]["cases"][0]["root"]["solution"]["seidel"][0][0]=1
    with pytest.raises(ValueError,match="invalid initial"):
        revision_manifest(SimpleNamespace(identity={}),{"probe":options},bad)
