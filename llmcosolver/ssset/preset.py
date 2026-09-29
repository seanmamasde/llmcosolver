"""The H192/L80/K8/E960/R2 training protocol."""

from pathlib import Path

from .config import DistConfig, LossConfig, RolloutConfig, TrainConfig, TreeConfig
from .train.runtime import RuntimeConfig


def tree_config():
    return TreeConfig(
        max_depth_H=192,
        lookahead_depth=80,
        k_children=8,
        expansions=960,
        max_expansions_per_node=2,
        overgenerate_factor=3,
        max_nodes_per_tree=12288,
        c_ucb=0.4,
        backup_rule="max",
        gamma=0.95,
        require_unique_actions=True,
        force_action_diversity=True,
        force_add_synthetic=True,
        force_remove_synthetic=True,
    )


def training_config(
    model,
    roots,
    repair,
    output,
    *,
    steps=1000000,
    resume=True,
    resume_from=None,
    wandb=False,
    run_name="gemma4-ssset",
    project="llmcosolver_tree_murphy",
):
    output = Path(output)
    return dict(
        train_cfg=TrainConfig(
            model_path=str(model),
            train_n_range=(5, 120),
            group_size_G=32,
            micro_batch_size=4,
            total_steps=steps,
            save_freq=1,
            curriculum_enabled=False,
            probe_interval=10,
            wandb_project=project,
        ),
        tree_cfg=tree_config(),
        rollout_cfg=RolloutConfig(temperature=1, top_p=1, max_new_tokens=24),
        loss_cfg=LossConfig(
            lr=3e-6,
            ppo_epochs=2,
            clip_ratio=0.2,
            clip_ratio_high=0.30,
            kl_coef=0.02,
            imitation_coef=0.1,
            max_train_examples_per_rank=256,
        ),
        runtime_cfg=RuntimeConfig(
            manifest_path=Path(roots),
            output_dir=output,
            log_jsonl_path=output / "metrics.jsonl",
            run_name=run_name,
            resume=resume,
            resume_from=None if resume_from is None else Path(resume_from),
            merge_final=False,
            wandb_enabled=wandb,
            use_vllm=True,
            vllm_kv_cache_gib=8,
            vllm_gpu_memory_utilization=0.55,
            root_action_horizon=192,
            repair_manifest=Path(repair),
            repair_examples_per_rank=64,
            repair_origin_step=0,
            repair_warmup_until=0,
            repair_length_cap=40,
            repair_coef=1.0,
            stop_file=output / "STOP_TRAINING",
        ),
        dist_cfg=DistConfig(),
    )


def configure_runtime():
    """Set the protocol's execution options before importing CUDA libraries."""
    import os

    os.environ.update(
        TG_USE_VLLM="1",
        TG_VLLM_POOL="1",
        TG_BATCH_EXPANSION="1",
        TG_OPEN_BOOST="1",
        TG_TORCH_COMPILE="0",
        TG_GRAD_CKPT="1",
        VLLM_RETURN_LOGPROBS="0",
        VLLM_MAX_NUM_SEQS="512",
        VLLM_ENFORCE_EAGER="0",
        NCCL_CUMEM_ENABLE="0",
        NCCL_NVLS_ENABLE="0",
    )
    os.environ.setdefault(
        "TG_VLLM_POOL_DIR", f"/tmp/ssset_{os.environ.get('MASTER_PORT', '0')}"
    )
    port_base = int(os.environ.get("SSSET_VLLM_PORT_BASE", "50000"))
    os.environ["VLLM_PORT"] = str(port_base + 100 * int(os.environ.get("RANK", "0")))
