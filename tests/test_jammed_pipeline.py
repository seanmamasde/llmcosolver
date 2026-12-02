import gzip
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/"examples/gemma4_equiangular"))
import jammed_pipeline
from jammed_pipeline import completed_sft,configure_rl
from health_jammed import assess
from llmcosolver.supervised_sft import rows_for,evaluation_splits


def test_action_loader_has_separate_trajectory_and_action_hashes(tmp_path):
    row={"kind":"REMOVE","action":{"action":"REMOVE","id":1}}
    p=tmp_path/"train.jsonl.gz"
    with gzip.open(p,"wt") as f:f.write(json.dumps(row)+"\n")
    action_sha=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest={"splits":{"train":{"sha256":"different-trajectory-hash","actions_sha256":action_sha}}}
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    assert rows_for(tmp_path,"train")==[row]
    manifest["splits"]["train"]["actions_sha256"]="bad"
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="checksum"):rows_for(tmp_path,"train")
    assert evaluation_splits({})==["validation","ood"]
    assert evaluation_splits({"evaluation_splits":["validation"]})==["validation"]
    with pytest.raises(ValueError):evaluation_splits({"evaluation_splits":["train"]})


def test_pipeline_requires_completed_new_sft_before_fresh_rl(tmp_path):
    for name in ("sft","rl"):(tmp_path/name).mkdir()
    cfg={"sft_adapter":"wrong","seed":47}
    (tmp_path/"rl/config.json").write_text(json.dumps(cfg))
    assert completed_sft(tmp_path/"sft") is None
    with pytest.raises(ValueError,match="completed SFT"):configure_rl(tmp_path)
    (tmp_path/"sft/finished.json").write_text(json.dumps({"step":5,"planned_steps":5,"completed":True}))
    with pytest.raises(ValueError,match="lacks"):configure_rl(tmp_path)
    (tmp_path/"sft/adapter").mkdir()
    (tmp_path/"sft/adapter/adapter_model.safetensors").write_bytes(b"new learned adapter")
    (tmp_path/"sft/latest.pt").write_bytes(b"checkpoint")
    actual=configure_rl(tmp_path)
    assert actual["sft_adapter"]==str(tmp_path/"sft/adapter")
    assert actual["sft_adapter_sha256"]==hashlib.sha256(b"new learned adapter").hexdigest()
    assert "parent_checkpoint" not in actual
    (tmp_path/"sft/adapter/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError,match="changed"):configure_rl(tmp_path)


def test_pipeline_resume_uses_current_rl_allocation(tmp_path,monkeypatch):
    for name,job in (("sft","old"),("rl","new")):
        (tmp_path/name).mkdir()
        (tmp_path/name/"config.json").write_text(json.dumps({"nodes":[{"jobid":job}]}))
    monkeypatch.setattr(sys,"argv",["jammed_pipeline.py","--root",str(tmp_path)])
    class OwnerChecked(Exception):pass
    owners=[]
    def owner(cfg):
        owners.append(cfg["jobid"])
        raise OwnerChecked
    monkeypatch.setattr(jammed_pipeline,"require_owner",owner)
    with pytest.raises(OwnerChecked):jammed_pipeline.main()
    (tmp_path/"rl/latest.pt").touch()
    with pytest.raises(OwnerChecked):jammed_pipeline.main()
    assert owners==["old","new"]


def test_hourly_health_detects_stall_and_nonfinite_metrics():
    pipeline={"stage":"rl","status":"running","started_at":10}
    progress={"round":20,"time":9000,"metrics":{"roots/strict_jammed_fraction":1,"update2/policy_tokens":0}}
    assert assess(pipeline,progress,{}, {},100,20,10000,{})["status"]=="healthy"
    bad={**progress,"time":1,"metrics":{"loss":float("nan"),"roots/strict_jammed_fraction":.5,"update2/policy_tokens":8}}
    result=assess(pipeline,bad,{}, {"rank0":"error"},5,20,10000,{})
    assert result["status"]=="attention" and len(result["issues"])==6


def test_pipeline_launches_all_nodes_and_propagates_peer_failure(tmp_path,monkeypatch):
    commands=[]
    class Process:
        def __init__(self,command,**kwargs):
            commands.append(command)
            self.returncode=1 if command[0]=="ssh" else None
            self.polls=0
        def poll(self):
            self.polls+=1
            if self.returncode is None and self.polls>5:self.returncode=0
            return self.returncode
    monkeypatch.setattr(jammed_pipeline.subprocess,"Popen",Process)
    monkeypatch.setattr(jammed_pipeline.time,"sleep",lambda seconds:None)
    cfg={"nodes":[{"compute_host":"node0"},{"compute_host":"node1"}],"host_python":"python",
         "project_root":str(tmp_path),"out":str(tmp_path)}
    assert jammed_pipeline.launch_stage(cfg,tmp_path/"config with space.json",None)==1
    assert len(commands)==2 and commands[0][-1]=="0" and commands[1][-2]=="node1"
    assert "'" in commands[1][-1] and "--node-rank 1" in commands[1][-1]
    assert json.loads((tmp_path/"failure_pipeline.json").read_text())["reason"]=="node launcher failed"
