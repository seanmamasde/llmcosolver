import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1] / "examples/gemma4_equiangular"))
from jammed_probe_revision import bind_revision, load_revision, revision_manifest
from train_jammed import initialize_training
from llmcosolver.learning import Example, LossConfig, update
from llmcosolver.api import SearchConfig
from llmcosolver.rollout_process import file_digest
from llmcosolver.search_probes import bind_probe_state, digest
from llmcosolver.training import Trainer
from test_learning import TinyLM


def fixture():
    old_options = dict(interval=20, max_seconds=300, per_root_seconds=150, repeats=2,
                       roots_per_split={"train":0, "validation":0, "ood":1})
    cfg = dict(context=8192, new_tokens=32, candidate_limit=64, nodes=[{}], gpus_per_node=8)
    base = dict(format="fixed-search-probes.v1", cases=[dict(id="old", root_id="old-root", cohort="ood")],
                search={}, data_identity={"dataset":"same"}, evaluation_only=True,
                unique_roots_per_cohort={"train":0, "validation":0, "ood":1})
    class Curriculum:
        def fixed_probes(self, options):
            assert options == old_options
            return copy.deepcopy(base)
    curriculum = Curriculum()
    base = revision_manifest(curriculum, {**cfg, "probe":old_options}, None)
    solution = {"seidel":[[0 if i == j else 1 for j in range(18)] for i in range(18)], "alpha":"1/5"}
    root = dict(parameters={"dimension":18,"alpha":"1/5"}, solution=solution,
                max_points=96, horizon=192, remaining=192, initial_size=18)
    extras = [dict(id=f"new-{seed}", root_id="new-root", cohort="ood", dimension=18,
                   root=copy.deepcopy(root), target_kind="improve_jammed_root", target_size=19,
                   initial_size=18, global_optimum=None, global_lower=57, seed=seed) for seed in (1,2)]
    options = {**old_options, "max_seconds":600, "roots_per_split":{"train":0,"validation":0,"ood":2}}
    manifest = {**base, "cases":[*base["cases"], *extras], "unique_roots_per_cohort":options["roots_per_split"]}
    previous_identity = {"runtime_sha256":{"trainer":"old"}, "training_data":"unchanged"}
    identity = {**previous_identity, "runtime_sha256":{"trainer":"new", "probe_helper":"new"}}
    revision = dict(format="jammed-probe-revision.v1", id="fixture", previous_options=old_options,
                    options=options, manifest=manifest, previous_training_identity_sha256=digest(previous_identity),
                    runtime_sha256=identity["runtime_sha256"],
                    previous_evaluation_state=dict(format="fixed-search-probes.v1", manifest_sha256=digest(base),
                        interval=20, max_seconds=300, per_root_seconds=150, search_semantics="placeholder"))
    return curriculum, {**cfg,"probe":options}, revision, previous_identity, identity, base


def test_revision_manifest_keeps_old_cases_and_covers_every_new_seed():
    curriculum, cfg, revision, _, _, base = fixture()
    manifest = revision_manifest(curriculum, cfg, revision)
    assert manifest["cases"][:len(base["cases"])] == base["cases"]
    assert len(manifest["cases"]) == 3 and manifest["unique_roots_per_cohort"]["ood"] == 2
    with pytest.raises(ValueError, match="budget"):
        revision_manifest(curriculum, {**cfg,"probe":{**cfg["probe"],"max_seconds":300}}, revision)
    bad = copy.deepcopy(revision)
    bad["manifest"]["cases"][1]["cohort"] = "train"
    with pytest.raises(ValueError, match="only append"):
        revision_manifest(curriculum, cfg, bad)
    bad = copy.deepcopy(revision)
    bad["manifest"]["cases"][2]["root"]["initial_size"] = 17
    with pytest.raises(ValueError, match="repeats disagree"):
        revision_manifest(curriculum, cfg, bad)


@pytest.mark.parametrize("kind", ["append", "search"])
def test_revision_resume_preserves_weights_adam_and_archives_probe_identity(tmp_path,kind):
    curriculum, cfg, revision, old_identity, identity, base = fixture() if kind=="append" else search_fixture()
    model = TinyLM()
    trainer = Trainer(model, torch.optim.AdamW(model.parameters()), None, loss_config=LossConfig(kl=0))
    update(model, trainer.optimizer, [Example((1,), (2,), imitation_weight=1)], LossConfig(kl=0))
    trainer.round, trainer.data_state = 172, old_identity
    old_state = bind_probe_state(trainer, base, revision["previous_options"], tmp_path)
    revision["previous_evaluation_state"] = old_state
    trainer.save(tmp_path/"latest.pt")
    weights, adam = copy.deepcopy(model.state_dict()), copy.deepcopy(trainer.optimizer.state_dict())
    with pytest.raises(ValueError, match="contract"):
        initialize_training(trainer, cfg, identity, tmp_path)
    with pytest.raises(ValueError, match="contract"):
        initialize_training(trainer, cfg, {**identity,"training_data":"changed"}, tmp_path, revision)
    assert initialize_training(trainer, cfg, identity, tmp_path, revision) == {"kind":"resume","round":172}
    manifest = revision_manifest(curriculum, cfg, revision)
    assert bind_revision(trainer, manifest, cfg["probe"], tmp_path, revision)
    archive = tmp_path/"probes/revisions"/digest(base)/"manifest.json"
    assert json.loads(archive.read_text()) == base
    assert json.loads((tmp_path/"probes/manifest.json").read_text()) == manifest
    assert not bind_revision(trainer, manifest, cfg["probe"], tmp_path, revision)
    # A crash before the next checkpoint can safely repeat the explicit transition.
    initialize_training(trainer, cfg, identity, tmp_path, revision)
    assert bind_revision(trainer, manifest, cfg["probe"], tmp_path, revision)
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    assert all(torch.equal(v,trainer.optimizer.state_dict()["state"][k][name])
               for k,state in adam["state"].items() for name,v in state.items())
    assert trainer.round == 172
    assert trainer.search_config.frontier_from_root is False
    trainer.data_state = identity
    trainer.save(tmp_path/"latest.pt")
    initialize_training(trainer, cfg, identity, tmp_path, revision)
    assert not bind_revision(trainer, manifest, cfg["probe"], tmp_path, revision)


def test_revision_file_requires_pinned_bytes_and_expected_options(tmp_path):
    _, cfg, revision, _, _, _ = fixture()
    path = tmp_path/"revision.json"
    path.write_text(json.dumps(revision))
    config = {**cfg,"probe_revision":{"path":str(path),"sha256":file_digest(path)}}
    assert load_revision(config) == revision
    with pytest.raises(ValueError, match="options"):
        load_revision({**config,"probe":{**cfg["probe"],"interval":21}})
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="checksum"):
        load_revision(config)


def test_revision_accepts_complete_search_budgets_without_time_caps():
    curriculum, cfg, revision, _, _, _ = fixture()
    cfg["probe"] = {**cfg["probe"], "max_seconds":None, "per_root_seconds":None}
    revision["options"] = cfg["probe"]
    manifest = revision_manifest(curriculum, cfg, revision)
    assert len(manifest["cases"]) == 3
    with pytest.raises(ValueError, match="budget-only"):
        revision_manifest(curriculum, {**cfg,"probe":{**cfg["probe"],"per_root_seconds":150}}, revision)


def search_fixture():
    curriculum,cfg,revision,old_identity,identity,base=fixture()
    previous=revision_manifest(curriculum,cfg,revision)
    search=json.loads(json.dumps(asdict(SearchConfig(lookahead=40,children=4,overgenerate=2,expansions=256,max_nodes=4096,force_kinds=()))))
    base["search"]=search;previous["search"]=search
    options={**cfg["probe"],"max_seconds":None,"per_root_seconds":None}
    class Fixed:
        def fixed_probes(self,options):return copy.deepcopy(base)
    manifest={**copy.deepcopy(previous),"search":{**search,"lookahead":128,"children":8,"overgenerate":1,
                "expansions":1024,"max_nodes":16384,"frontier_from_root":True}}
    revision={**revision,"format":"jammed-probe-revision.v2","previous_options":options,"options":options,
              "previous_manifest":previous,"manifest":manifest,
              "previous_evaluation_state":{**revision["previous_evaluation_state"],"manifest_sha256":digest(previous),
                  "max_seconds":None}}
    revision["previous_evaluation_state"].pop("per_root_seconds",None)
    return Fixed(),{**cfg,"probe":options},revision,old_identity,identity,previous


def test_chained_search_revision_keeps_all_cases_and_training_scope():
    curriculum,cfg,revision,_,_,previous=search_fixture()
    manifest=revision_manifest(curriculum,cfg,revision)
    assert manifest["cases"]==previous["cases"]
    assert manifest["search"]["expansions"]==1024 and manifest["search"]["frontier_from_root"]
    bad=copy.deepcopy(revision);bad["manifest"]["cases"][0]["seed"]=999
    with pytest.raises(ValueError,match="preserve every case"):
        revision_manifest(curriculum,cfg,bad)
    bad=copy.deepcopy(revision);bad["manifest"]["search"]["horizon"]=193
    with pytest.raises(ValueError,match="only change search budgets"):
        revision_manifest(curriculum,cfg,bad)
    bad=copy.deepcopy(revision);bad["manifest"]["search"]["expansions"]=128
    with pytest.raises(ValueError,match="not reduce"):
        revision_manifest(curriculum,cfg,bad)
    bad=copy.deepcopy(revision);bad["previous_manifest"]["cases"][-1]["seed"]=999
    with pytest.raises(ValueError,match="base manifest"):
        revision_manifest(curriculum,cfg,bad)


def test_repair_revision_pins_full_identity_and_preserves_all_cases_and_optimizer(tmp_path):
    from llmcosolver.equiangular_jammed import REPAIR_PROMPT
    from types import SimpleNamespace
    _,cfg,revision,old,identity,previous=search_fixture()
    previous["cases"][0]["root"]={"solution":{"seidel":[]}}
    old={**old,"curriculum":{"old":"data"},"teacher":"old"}
    identity={**identity,"curriculum":{"new":"verified_data"},"teacher":"full_target"}
    curriculum=SimpleNamespace(identity=identity["curriculum"])
    manifest={**previous,"data_identity":curriculum.identity,
              "search":{**previous["search"],"repair_planning":True},
              "cases":[{**c,"root":{**c["root"],"prompt_version":REPAIR_PROMPT}} for c in previous["cases"]]}
    model=TinyLM()
    trainer=Trainer(model,torch.optim.AdamW(model.parameters()),None,loss_config=LossConfig(kl=0))
    update(model,trainer.optimizer,[Example((1,),(2,),imitation_weight=1)],LossConfig(kl=0))
    trainer.round,trainer.data_state=559,old
    old_state=bind_probe_state(trainer,previous,cfg["probe"],tmp_path)
    trainer.save(tmp_path/"latest.pt")
    weights,adam=copy.deepcopy(model.state_dict()),copy.deepcopy(trainer.optimizer.state_dict())
    revision={**revision,"format":"jammed-probe-revision.v3","previous_manifest":previous,
              "previous_evaluation_state":old_state,"manifest":manifest,
              "previous_training_identity_sha256":digest(old),"training_identity_sha256":digest(identity),
              "checkpoint_sha256":file_digest(tmp_path/"latest.pt")}
    assert revision_manifest(curriculum,cfg,revision)==manifest
    result=initialize_training(trainer,cfg,identity,tmp_path,revision)
    assert result["kind"]=="curriculum_revision" and result["round"]==559 and result["adam_steps"]==[1]
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    assert all(torch.equal(v,trainer.optimizer.state_dict()["state"][k][name])
               for k,s in adam["state"].items() for name,v in s.items())
    assert bind_revision(trainer,manifest,cfg["probe"],tmp_path,revision)
    bad=copy.deepcopy(revision)
    bad["manifest"]["cases"][0]["seed"]=999
    with pytest.raises(ValueError,match="preserve all"):
        revision_manifest(curriculum,cfg,bad)
    with pytest.raises(ValueError,match="resume contract"):
        initialize_training(trainer,cfg,{**identity,"world_size":4},tmp_path,revision)
    trainer.data_state=identity
    trainer.save(tmp_path/"latest.pt")
    assert initialize_training(trainer,cfg,identity,tmp_path,revision)=={"kind":"resume","round":559}


def test_ood_schedule_revision_keeps_training_state_and_original_cases(tmp_path):
    from types import SimpleNamespace
    _,cfg,revision,old,identity,previous=search_fixture()
    old={**old,"probe_interval":20}
    options={**cfg["probe"],"interval":25,"start_round":600,
             "cohort_intervals":{"train":100,"validation":100,"ood":25,"ood_frontier":25},
             "roots_per_split":{**cfg["probe"]["roots_per_split"],"ood_frontier":0},"retain_traces":True}
    identity={**identity,"probe_interval":25,"probe_schedule":{k:options[k] for k in ("start_round","cohort_intervals")}}
    curriculum=SimpleNamespace(identity=previous["data_identity"])
    manifest={**copy.deepcopy(previous),"unique_roots_per_cohort":options["roots_per_split"],"search_by_cohort":{
        s:{**previous["search"],"expansions":2048,"max_nodes":32768,"resamples":4} for s in ("ood","ood_frontier")}}
    model=TinyLM()
    trainer=Trainer(model,torch.optim.AdamW(model.parameters()),None,loss_config=LossConfig(kl=0))
    update(model,trainer.optimizer,[Example((1,),(2,),imitation_weight=1)],LossConfig(kl=0))
    trainer.round,trainer.data_state=599,old
    old_state=bind_probe_state(trainer,previous,cfg["probe"],tmp_path)
    trainer.save(tmp_path/"latest.pt")
    weights,adam=copy.deepcopy(model.state_dict()),copy.deepcopy(trainer.optimizer.state_dict())
    revision={**revision,"format":"jammed-probe-revision.v4","previous_manifest":previous,"manifest":manifest,
              "options":options,"previous_evaluation_state":old_state,"previous_training_identity_sha256":digest(old),
              "training_identity_sha256":digest(identity),"checkpoint_sha256":file_digest(tmp_path/"latest.pt")}
    cfg={**cfg,"probe":options}
    assert revision_manifest(curriculum,cfg,revision)==manifest
    result=initialize_training(trainer,cfg,identity,tmp_path,revision)
    assert result["kind"]=="evaluation_revision" and result["round"]==599
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    assert all(torch.equal(v,trainer.optimizer.state_dict()["state"][k][name])
               for k,s in adam["state"].items() for name,v in s.items())
    assert bind_revision(trainer,manifest,options,tmp_path,revision)
    assert trainer.evaluation_state["cohort_intervals"]==options["cohort_intervals"]
    bad=copy.deepcopy(revision);bad["manifest"]["cases"][0]["seed"]=3
    with pytest.raises(ValueError,match="preserve original"):
        revision_manifest(curriculum,cfg,bad)


def test_schedule_only_revision_preserves_optimizer_and_resumes_without_probe_reset(tmp_path):
    from types import SimpleNamespace
    from llmcosolver.search_probes import probe_due
    _,cfg,revision,old,identity,manifest=search_fixture()
    previous_options={**cfg["probe"],"interval":25,"start_round":600,
                      "cohort_intervals":{"train":100,"validation":100,"ood":25,"ood_frontier":25}}
    options={**previous_options,"interval":100,"start_round":700,
             "cohort_intervals":{s:100 for s in previous_options["cohort_intervals"]}}
    old={**old,"probe_interval":25,"probe_schedule":{k:previous_options[k] for k in ("start_round","cohort_intervals")}}
    identity={**identity,"probe_interval":100,"probe_schedule":{k:options[k] for k in ("start_round","cohort_intervals")}}
    curriculum=SimpleNamespace(identity=manifest["data_identity"])
    cfg={**cfg,"probe":options}
    model=TinyLM()
    trainer=Trainer(model,torch.optim.AdamW(model.parameters()),None,loss_config=LossConfig(kl=0))
    update(model,trainer.optimizer,[Example((1,),(2,),imitation_weight=1)],LossConfig(kl=0))
    trainer.round,trainer.data_state=676,old
    previous_state=bind_probe_state(trainer,manifest,previous_options,tmp_path)
    trainer.save(tmp_path/"latest.pt")
    weights,adam=copy.deepcopy(model.state_dict()),copy.deepcopy(trainer.optimizer.state_dict())
    revision={**revision,"format":"jammed-probe-revision.v5","previous_manifest":manifest,"manifest":manifest,
              "previous_options":previous_options,"options":options,"previous_evaluation_state":previous_state,
              "previous_training_identity_sha256":digest(old),"training_identity_sha256":digest(identity),
              "checkpoint_sha256":file_digest(tmp_path/"latest.pt")}
    path=tmp_path/"revision.json";path.write_text(json.dumps(revision))
    assert load_revision({**cfg,"probe_revision":{"path":str(path),"sha256":file_digest(path)}})==revision
    assert revision_manifest(curriculum,cfg,revision)==manifest
    result=initialize_training(trainer,cfg,identity,tmp_path,revision)
    assert result["kind"]=="evaluation_revision" and result["round"]==676 and result["adam_steps"]==[1]
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
    assert all(torch.equal(v,trainer.optimizer.state_dict()["state"][k][name])
               for k,state in adam["state"].items() for name,v in state.items())
    trainer.pending_probe={"round":676,"manifest_sha256":digest(manifest)}
    with pytest.raises(ValueError,match="pending"):
        bind_revision(trainer,manifest,options,tmp_path,revision)
    trainer.pending_probe=None
    assert bind_revision(trainer,manifest,options,tmp_path,revision)
    assert not probe_due(trainer.round,options)
    assert json.loads((tmp_path/"probes/revisions"/digest(previous_state)/"enablement.json").read_text())["interval"]==25
    assert json.loads((tmp_path/"probes/manifest.json").read_text())==manifest
    assert not bind_revision(trainer,manifest,options,tmp_path,revision)
    bad=copy.deepcopy(revision);bad["manifest"]=copy.deepcopy(manifest);bad["manifest"]["cases"][0]["seed"]=999
    with pytest.raises(ValueError,match="preserve all"):
        revision_manifest(curriculum,cfg,bad)
    with pytest.raises(ValueError,match="all-cohort100"):
        revision_manifest(curriculum,{**cfg,"probe":{**options,"per_root_seconds":150}},revision)
    with pytest.raises(ValueError,match="resume contract"):
        initialize_training(trainer,cfg,{**identity,"training_data":"changed"},tmp_path,revision)
    # Repeating a migration after interruption still retains the previous Adam state.
    initialize_training(trainer,cfg,identity,tmp_path,revision)
    assert bind_revision(trainer,manifest,options,tmp_path,revision)
    trainer.data_state=identity
    trainer.save(tmp_path/"latest.pt")
    assert initialize_training(trainer,cfg,identity,tmp_path,revision)=={"kind":"resume","round":676}
    assert not bind_revision(trainer,manifest,options,tmp_path,revision)
