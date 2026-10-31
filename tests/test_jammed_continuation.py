import copy
from pathlib import Path
import sys

import pytest

torch=pytest.importorskip("torch")
sys.path.insert(0,str(Path(__file__).parents[1]/"examples/gemma4_equiangular"))
from train_jammed import load_parent, initialize_training
from llmcosolver.api import SearchConfig
from llmcosolver.learning import Example,LossConfig,action_logprobs,update
from llmcosolver.equiangular_jammed import failed_teacher_ids
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import digest,aggregate_probes,probe_due
from llmcosolver.training import Trainer
from test_learning import TinyLM


def test_parent_migration_retains_adapter_adam_and_rebinds_data(tmp_path):
    model=TinyLM();optimizer=torch.optim.AdamW(model.parameters())
    trainer=Trainer(model,optimizer,None,reference_id="same-reference",loss_config=LossConfig(kl=0))
    update(model,optimizer,[Example((1,),(2,),imitation_weight=1)],LossConfig(kl=0))
    trainer.round=148;trainer.data_state={"old_data":"v1"};trainer.evaluation_state={"old_probe":"v1"}
    path=tmp_path/"parent.pt";trainer.save(path)
    weights=copy.deepcopy(model.state_dict());adam=copy.deepcopy(optimizer.state_dict())
    requested=SearchConfig(force_kinds=())
    trainer.search_config=requested
    cfg={"parent_checkpoint":str(path),"parent_checkpoint_sha256":file_digest(path),
         "parent_identity_sha256":digest(trainer.data_state)}
    report=load_parent(trainer,cfg,{"new_data":"jammed"})
    assert trainer.round==148 and trainer.data_state=={"new_data":"jammed"}
    assert trainer.evaluation_state=={} and trainer.search_config==requested
    assert report["optimizer_preserved"]
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    assert all(torch.equal(v,optimizer.state_dict()["state"][k][name]) for k,s in adam["state"].items() for name,v in s.items())
    with pytest.raises(ValueError,match="checksum"):
        load_parent(trainer,{**cfg,"parent_checkpoint_sha256":"wrong"},{})


def test_fresh_rl_from_sft_has_no_parent_adam_or_policy_state(tmp_path):
    model=TinyLM();optimizer=torch.optim.AdamW(model.parameters())
    trainer=Trainer(model,optimizer,None,reference_id="new-sft",loss_config=LossConfig(kl=0))
    before=copy.deepcopy(model.state_dict())
    cfg={"sft_adapter":"finished-sft/adapter","sft_adapter_sha256":"verified"}
    identity={"curriculum":"new-jammed","reference_id":"new-sft"}
    result=initialize_training(trainer,cfg,identity,tmp_path)
    assert result["kind"]=="fresh_sft_reference" and result["adam_steps"]==[]
    assert trainer.round==0 and not optimizer.state and trainer.data_state==identity
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    update(model,optimizer,[Example((1,),(2,),imitation_weight=1)],LossConfig(kl=0))
    trainer.round=1;trainer.save(tmp_path/"latest.pt")
    assert initialize_training(trainer,cfg,identity,tmp_path)=={"kind":"resume","round":1}
    with pytest.raises(ValueError,match="contract"):
        initialize_training(trainer,cfg,{"different":True},tmp_path)


def test_failed_policy_gets_separate_teacher_optimizer_signal():
    model=TinyLM();optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    group={"complete":True,"initial_size":10,"best_sizes":[10,10],"examples":[]}
    assert failed_teacher_ids([group],[{"trajectory_id":"same-root"}])==["same-root"]
    teacher=Example((1,),(2,),imitation_weight=1)
    before=float(action_logprobs(model,[teacher]).detach())
    policy=update(model,optimizer,group["examples"],LossConfig(kl=0))
    imitation=update(model,optimizer,[teacher],LossConfig(kl=0,imitation=1),train_mode=True)
    assert policy["optimizer_steps"]==0 and imitation["optimizer_steps"]==1
    assert imitation["policy_tokens"]==0 and imitation["imitation_tokens"]==1
    assert float(action_logprobs(model,[teacher]).detach())>before


def test_open_probe_distinguishes_root_gain_from_new_lower_bound():
    rows=[dict(id=str(i),cohort="ood",dimension=18,root_bucket="strict_jammed",target_size=start+1,
               initial_size=start,global_lower=57,global_optimum=None,best_size=best,complete=False,
               stop_reason="walltime_budget") for i,(start,best) in enumerate(((55,56),(57,58)))]
    metrics=aggregate_probes({"cases":[{"id":r["id"]} for r in rows]},rows,20)
    assert metrics["probe_ood_fixed/jammed_improvement_fraction"]==1
    assert metrics["probe_ood_fixed/published_lower_bound_improvements"]==1
    assert metrics["probe_ood_fixed/published_lower_bound_improvement_fraction"]==.5
    assert probe_due(20,{"interval":20}) and not probe_due(19,{"interval":20})
