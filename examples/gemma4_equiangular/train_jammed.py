"""Strict jammed group RL with failure-gated same-root imitation and fixed probes.

Continuation changes the data/prompt contract explicitly while retaining the
verified frozen reference, learned adapter and Adam state from its parent run.
"""

from datetime import timedelta
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import site
import time

site.addsitedir(os.environ.get("EQL_CPU_SITE", ""))

from llmcosolver.api import SearchConfig
from llmcosolver.backends import stop_ids
from llmcosolver.equiangular_jammed import Curriculum, environment
from llmcosolver.group_rollouts import COLLECTOR_SEMANTICS, collect_group
from llmcosolver.learning import LossConfig, update
from llmcosolver.models import load_lora
from llmcosolver.online_rl import checkpoint, disk_metrics, disk_stop_reason, stage_sft_base
from llmcosolver.rollout_process import SubprocessVllmPolicy, file_digest
from llmcosolver.search_probes import bind_probe_state, digest, evaluate_fixed_probes, probe_due
from llmcosolver.search_trace import json_value
from llmcosolver.supervised_sft import atomic_json, encode_row
from llmcosolver.training import Trainer, TrainConfig


def load_parent(trainer, cfg, identity):
    """Only this declared parent contract may cross the curriculum boundary."""
    import torch
    path = Path(cfg["parent_checkpoint"])
    if file_digest(path) != cfg["parent_checkpoint_sha256"]:
        raise ValueError("parent checkpoint checksum differs")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if digest(state["data_state"]) != cfg["parent_identity_sha256"]:
        raise ValueError("parent curriculum identity differs")
    requested = trainer.search_config
    trainer.search_config = SearchConfig(**state["search_config"])
    trainer.load(path)
    # load() verifies the model, optimizer, loss, training and frozen reference.
    trainer.search_config = requested
    trainer.data_state = identity
    trainer.evaluation_state = {}
    return {"source": str(path), "sha256": cfg["parent_checkpoint_sha256"], "round": trainer.round,
            "old_data_identity": state["data_state"], "new_data_identity": identity,
            "optimizer_preserved": True, "adapter_preserved": True,
            "adam_steps": sorted({int(s["step"]) for s in trainer.optimizer.state.values() if "step" in s})}


def initialize_training(trainer, cfg, identity, out):
    """Restore this run, explicitly migrate a parent, or start a fresh RL adapter."""
    if (out/"latest.pt").exists():
        trainer.load(out/"latest.pt")
        if trainer.data_state != identity:
            raise ValueError("jammed resume contract changed")
        return {"kind":"resume", "round":trainer.round}
    if cfg.get("parent_checkpoint"):
        return {"kind":"parent_migration", **load_parent(trainer,cfg,identity)}
    if trainer.round or trainer.optimizer.state:
        raise ValueError("fresh RL requires a fresh adapter optimizer")
    trainer.data_state = identity
    return {"kind":"fresh_sft_reference", "round":0, "sft_adapter":cfg["sft_adapter"],
            "sft_adapter_sha256":cfg["sft_adapter_sha256"], "adam_steps":[], "reference_id":trainer.reference_id}


def main():
    import torch
    import torch.distributed as dist
    import wandb

    cfg = json.loads(Path(os.environ["EQL_RL_CONFIG"]).read_text())
    out = Path(cfg["out"])
    rank, world, local = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))
    if world != len(cfg["nodes"])*cfg["gpus_per_node"] or f"job_{cfg['nodes'][0]['jobid']}" not in Path("/proc/self/cgroup").read_text():
        raise RuntimeError("training must stay in its declared allocation")
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=40), device_id=device)
    policy = logger = None
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def gather(value):
        values = [None]*world
        dist.all_gather_object(values, value)
        return values

    def phase(name, **extra):
        atomic_json(out/"workers"/f"rank{rank}.json", dict(phase=name,time=time.time(),**extra))

    try:
        if cfg.get("parent_checkpoint"):
            model_path = Path(cfg["reference_model_path"])
        else:
            adapter = Path(cfg["sft_adapter"])
            if file_digest(adapter/"adapter_model.safetensors") != cfg["sft_adapter_sha256"]:
                raise ValueError("fresh SFT adapter checksum differs")
            phase("stage_sft_base")
            if local == 0:
                stage_sft_base(cfg)
            dist.barrier()
            model_path = Path(cfg["local_root"])/"merged_sft"
        stage = json.loads((model_path/"stage_manifest.json").read_text())
        reference = hashlib.sha256(json.dumps(stage, sort_keys=True).encode()).hexdigest()
        if (cfg.get("reference_id") is not None and reference != cfg["reference_id"]) or len(set(gather(reference))) != 1:
            raise ValueError("frozen reference changed")
        curriculum = Curriculum(cfg)
        phase("model_loading")
        torch.manual_seed(cfg["seed"])
        model, tokenizer = load_lora(str(model_path), device=str(device))
        model.config.use_cache = False
        if hasattr(model.config,"text_config"): model.config.text_config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        optimizer = torch.optim.AdamW([p for _,p in sorted(model.named_parameters()) if p.requires_grad], lr=cfg["lr"])
        trainer = Trainer(model,optimizer,None,tokenizer=tokenizer,reference_id=reference,
                          search_config=SearchConfig(**cfg["search"]),loss_config=LossConfig(**cfg["loss"]),
                          train_config=TrainConfig(**cfg["training"]))
        identity = dict(collector=COLLECTOR_SEMANTICS,group=cfg["group"],curriculum=curriculum.identity,
                        reference_id=reference,world_size=world,context=cfg["context"],new_tokens=cfg["new_tokens"],
                        seed=cfg["seed"],teacher="completed_group_no_improvement_then_same_root_CE",
                        stop_ids=sorted(stop_ids(model,tokenizer)|{int(tokenizer.eos_token_id)}),
                        parent_checkpoint_sha256=cfg.get("parent_checkpoint_sha256"),
                        sft_adapter_sha256=cfg.get("sft_adapter_sha256"),
                        runtime_sha256={str(path.relative_to(Path(cfg["project_root"]))):file_digest(path) for path in
                            [Path(__file__), *[Path(cfg["project_root"])/"llmcosolver"/name for name in
                                ("equiangular_jammed.py","group_rollouts.py","search.py","search_probes.py","learning.py")]]},
                        math_sha256={name:file_digest(Path(cfg["math_root"])/"extremal"/name) for name in
                            ("sign_env.py","problems/equiangular_lines/extension.py")},
                        probe_interval=20,capacity=96)
        continuing = (out/"latest.pt").exists()
        initialized = initialize_training(trainer,cfg,identity,out)
        if rank == 0:
            atomic_json(out/"initialization.json",initialized)
            if initialized["kind"] == "parent_migration":
                atomic_json(out/"migration.json",initialized)
        trainer.data_state = identity
        parent_round = cfg.get("parent_round", 0)
        if trainer.round < parent_round: raise ValueError("checkpoint predates declared curriculum parent")
        if rank == 0:
            logger = wandb.init(project=cfg["wandb_project"],entity=cfg["wandb_entity"],id=cfg["wandb_id"],
                                name=cfg["run_name"],resume="must" if continuing else "allow",mode="online",dir=str(out),config=None if continuing else cfg)
            if logger.offline: raise RuntimeError("online tracking required")
            logger.define_metric("rl/round"); logger.define_metric("*",step_metric="rl/round")
            atomic_json(out/"effective_config.json",{**cfg,"identity":identity})
            atomic_json(out/"wandb_run.json",dict(id=logger.id,url=logger.url))
        phase("inference_loading",round=trainer.round)
        gc.collect(); torch.cuda.empty_cache()
        policy = SubprocessVllmPolicy(cfg,str(model_path),tokenizer,Path(cfg["local_root"])/f"rank{rank}",local,stop_ids(model,tokenizer))
        trainer.policy = policy
        probe_manifest = curriculum.fixed_probes(cfg["probe"])
        probe_manifest["rollout"] = dict(context=cfg["context"],new_tokens=cfg["new_tokens"],
                                          candidate_limit=cfg["candidate_limit"],sampling="temperature=1,top_p=1,top_k=all")
        if len(set(gather(digest(probe_manifest)))) != 1: raise ValueError("probe mismatch across ranks")
        bind_probe_state(trainer,probe_manifest,cfg["probe"],out,write=rank==0)
        dist.barrier()

        def log(step, metrics):
            if rank == 0:
                payload = {"rl/round":step,"rl/curriculum_round":step-parent_round,"time":time.time(),**metrics}
                logger.log(payload)
                with (out/"metrics.jsonl").open("a") as f: f.write(json.dumps(payload,allow_nan=False)+"\n")
                atomic_json(out/"progress.json",dict(round=step,curriculum_round=step-parent_round,time=time.time(),status="training",metrics=metrics))
                print("JAMMED_RL_UPDATE",json.dumps(payload),flush=True)

        cutoff = cfg["deadline"]-cfg["shutdown_margin"]

        def probe():
            phase("fixed_jammed_probe",round=trainer.round)
            metrics = evaluate_fixed_probes(model,policy,probe_manifest,environment,cfg["probe"],out,trainer.round,rank,world,cutoff)
            checkpoint(trainer,tokenizer,out,rank)
            log(trainer.round,metrics)

        if not continuing and cfg.get("initial_probe",True): probe()
        reason = "round_limit"
        for step in range(trainer.round+1,cfg["max_rounds"]+1):
            why = disk_stop_reason(disk_metrics(cfg),cfg)
            if stopped or (out/"STOP_RL").exists(): why = "requested_stop"
            if time.time()+cfg["round_admission_seconds"]+cfg["probe"]["max_seconds"] >= cutoff: why = "allocation_deadline"
            reasons = gather(why)
            if any(reasons): reason = next(r for r in reasons if r); break
            phase("jammed_rollout",round=step)
            started = time.monotonic()
            envs, roots = curriculum.sample(cfg["seed"]+step*100003+rank*997)
            deadline = min(cutoff-120,time.time()+cfg["round_seconds"])
            model.eval()
            optimizer.zero_grad(set_to_none=True)
            policy.begin_rollout(model)
            groups = []
            try:
                for i,env in enumerate(envs):
                    groups.append(collect_group(env,policy,**cfg["group"],seed=cfg["seed"]+step*100003+rank*997+i,deadline=deadline))
            finally: policy.end_rollout()
            samples = [e for g in groups for e in g["examples"]]
            if len(samples)>trainer.config.max_policy_examples:
                samples = random.Random(cfg["seed"]+step+rank).sample(samples,trainer.config.max_policy_examples)
            teachers, teacher_stats = curriculum.teachers(groups,roots,cfg["seed"]+step+rank)
            phase("jammed_update",round=step,policy_examples=len(samples),teacher_examples=len(teachers))
            updates = [update(model,optimizer,samples,trainer.loss_config,pad_id=tokenizer.pad_token_id)
                       for _ in range(trainer.config.rl_updates)]
            experts = [encode_row(tokenizer,row,cfg["context"],cfg["new_tokens"]) for row in teachers]
            for _ in range(trainer.config.expert_updates):
                updates.append(update(model,optimizer,experts,LossConfig(**{**cfg["loss"],"kl":0.,"imitation":trainer.config.expert_coefficient}),
                                      pad_id=tokenizer.pad_token_id,train_mode=True))
            optimizer.zero_grad(set_to_none=True)
            summaries = gather(dict(rank=rank,roots=roots,teacher=teacher_stats,policy_examples=len(samples),
                                    complete_groups=sum(g["complete"] for g in groups),
                                    informative_groups=sum(bool(g["examples"]) for g in groups),
                                    improved_roots=sum(max(g["best_sizes"])>g["initial_size"] for g in groups),
                                    best_sizes=[g["best_sizes"] for g in groups],rollout=policy.stats,
                                    adapter_sha256=policy.adapter_sha256,seconds=time.monotonic()-started))
            if len({s["adapter_sha256"] for s in summaries})!=1: raise RuntimeError("policy versions differ")
            slot = step % cfg["trace_slots"]
            path = out/"rollouts"/f"rank{rank}_slot{slot}.json.gz"; path.parent.mkdir(exist_ok=True)
            with gzip.open(path,"wt",compresslevel=1) as f:
                json.dump(dict(round=step,roots=roots,groups=groups,teacher=teacher_stats,teacher_examples=teachers),f,default=json_value)
            trainer.round = step
            metrics = {f"update{i}/{k}":v for i,u in enumerate(updates) for k,v in u.items()}
            metrics.update({"roots/strict_jammed_fraction":1.,"roots/groups":sum(len(s["roots"]) for s in summaries),
                            "roots/improved":sum(s["improved_roots"] for s in summaries),
                            "groups/informative":sum(s["informative_groups"] for s in summaries),
                            "groups/complete":sum(s["complete_groups"] for s in summaries),
                            "teacher/failed_roots":sum(s["teacher"]["failed_roots"] for s in summaries),
                            "teacher/selected_actions":sum(s["teacher"]["teacher_actions_selected"] for s in summaries),
                            "samples/policy_examples":sum(s["policy_examples"] for s in summaries),
                            "train/round_seconds":max(s["seconds"] for s in summaries),**disk_metrics(cfg)})
            for d in sorted({r["dimension"] for s in summaries for r in s["roots"]}):
                metrics[f"roots/d{d}"] = sum(r["dimension"] == d for s in summaries for r in s["roots"])
            metrics["roots/improvement_fraction"] = metrics["roots/improved"]/metrics["roots/groups"]
            for k in policy.stats:
                metrics[f"rollout/{k}"] = max(s["rollout"][k] for s in summaries) if "error" in k else sum(s["rollout"][k] for s in summaries)
            if probe_due(step-parent_round,cfg["probe"]): probe()
            elif step % cfg["save_interval"] == 0 or step == parent_round+1: checkpoint(trainer,tokenizer,out,rank)
            log(step,metrics)
            if rank == 0: atomic_json(out/"latest_round.json",dict(round=step,workers=summaries,updates=updates))
        checkpoint(trainer,tokenizer,out,rank)
        if rank == 0:
            atomic_json(out/"finished.json",dict(round=trainer.round,reason=reason,finished_at=time.time(),wandb_url=logger.url))
            atomic_json(out/"progress.json",dict(round=trainer.round,status="stopped",reason=reason,time=time.time()))
    except BaseException:
        import traceback
        atomic_json(out/f"failure_rank{rank}.json",dict(time=time.time(),traceback=traceback.format_exc()))
        raise
    finally:
        if policy is not None: policy.close()
        if logger is not None: logger.finish()
        dist.destroy_process_group()


if __name__=="__main__": main()
