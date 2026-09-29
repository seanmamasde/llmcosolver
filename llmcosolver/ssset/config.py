"""Shared immutable experiment configuration; safe to import without torch."""

from __future__ import annotations

import math
from dataclasses import dataclass

SEARCH_PROTOCOL = "budget-best-v1"


@dataclass(frozen=True)
class TreeConfig:
    """Shared bounded search and proposal-widening configuration."""

    c_ucb: float = 1.4
    k_children: int = 4
    expansions: int = 24
    max_depth_H: int = 40
    max_nodes_per_tree: int = 96
    require_unique_actions: bool = True
    overgenerate_factor: int = 1
    backup_rule: str = "max"
    gamma: float = 0.95
    force_action_diversity: bool = True
    force_remove_synthetic: bool = False
    force_add_synthetic: bool = False
    max_expansions_per_node: int = 3
    lookahead_depth: int = 0

    def __post_init__(self) -> None:
        for name in (
            "k_children",
            "max_nodes_per_tree",
            "overgenerate_factor",
            "max_expansions_per_node",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.expansions < 0 or self.max_depth_H < 0:
            raise ValueError("search budgets must be nonnegative")
        if self.lookahead_depth < 0:
            raise ValueError("lookahead_depth must be nonnegative")
        if not math.isfinite(self.c_ucb) or self.c_ucb < 0:
            raise ValueError("c_ucb must be finite and nonnegative")
        if self.backup_rule not in {"max", "mean"} or not 0 <= self.gamma <= 1:
            raise ValueError("invalid backup_rule or gamma")


@dataclass(frozen=True)
class RolloutConfig:
    """Policy sampling for one-move generations."""

    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 24
    generation_batch_size: int = 16
    enable_thinking: bool = False


@dataclass(frozen=True)
class RewardConfig:
    """Size-first reward with an efficiency tie-break; historical modes remain explicit."""

    reward_mode: str = "budget"
    efficiency_bonus: float = 0.25
    invalid_reward: float = 0.0
    feasible_base: float = 1.0
    beta: float = 10.0
    rho0: float = 0.84
    reward_convex_lambda: float = 1.0
    delta_infeasible: float = -1.0
    delta_clip: float = 1.0
    remove_step_cost: float = 0.0
    shape_lambda: float = 0.0

    def __post_init__(self) -> None:
        if self.reward_mode not in {
            "budget",
            "frontier",
            "absolute",
            "convex",
            "delta",
            "phi",
        }:
            raise ValueError(f"unknown reward_mode: {self.reward_mode}")
        if not 0 <= self.efficiency_bonus < 1:
            raise ValueError("efficiency_bonus must be in [0, 1)")
        if self.reward_mode == "budget" and (
            self.remove_step_cost != 0 or self.shape_lambda != 0
        ):
            raise ValueError(
                "budget reward requires remove_step_cost=0 and shape_lambda=0"
            )


@dataclass(frozen=True)
class LossConfig:
    """Masked clipped GRPO update."""

    clip_ratio: float = 0.2
    clip_ratio_high: float = 0.28
    kl_coef: float = 0.02
    kl_estimator: str = "k3"
    lr: float = 3e-6
    ppo_epochs: int = 2
    normalize_advantage_by_std: bool = True
    max_train_examples_per_rank: int = 0
    imitation_coef: float = 0.1

    def __post_init__(self) -> None:
        if not math.isfinite(self.imitation_coef) or self.imitation_coef < 0:
            raise ValueError("imitation_coef must be finite and nonnegative")
        if self.ppo_epochs < 1:
            raise ValueError("ppo_epochs must be positive")


@dataclass(frozen=True)
class DistConfig:
    """Distributed backend selector (driven by an Accelerate config)."""

    zero_stage: int = 0
    fsdp: bool = False
    offload: bool = False


@dataclass(frozen=True)
class DataConfig:
    """decision-7 filtering of all_combinations into a training manifest."""

    min_n: int = 16
    min_set_size: int = 6
    nonfrontier_size_margin: int = 2
    reservoir_cap_per_n_len: int = 200
    sft_rows: int = 30_000
    sft_mix: tuple[float, float, float] = (0.30, 0.60, 0.10)


@dataclass(frozen=True)
class TrainConfig:
    """Model + LoRA + GRPO loop + train/eval n ranges."""

    model_path: str = "models/gemma-4-26B-A4B"
    lora_r: int = 32
    lora_alpha: int = 32
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    group_size_G: int = 8
    difficulty_aware_roots: bool = True
    root_difficulty_decay: float = 0.9
    root_difficulty_floor: float = 0.1
    difficulty_gap_mode: str = "delta"
    curriculum_enabled: bool = True
    curriculum_stage_boundaries: tuple[int, ...] = (40, 80, 120)
    curriculum_stage_max_removals: tuple[int, ...] = (1, 2, 3, 6)
    curriculum_stage_max_gap: tuple[int, ...] = (4, 8, 13, 43)
    curriculum_stage_max_n: tuple[int, ...] = (60, 90, 115, 211)
    micro_batch_size: int = 2
    total_steps: int = 60
    save_freq: int = 30
    train_n_range: tuple[int, int] = (16, 40)
    eval_n_range: tuple[int, int] = (1, 115)
    eval_ood_range: tuple[int, int] = (116, 211)
    wandb_project: str = "llmcosolver_tree_murphy"
    probe_interval: int = 0
    probe_num_roots: int = 32

    def __post_init__(self) -> None:
        expected = len(self.curriculum_stage_boundaries) + 1
        for name in (
            "curriculum_stage_max_removals",
            "curriculum_stage_max_gap",
            "curriculum_stage_max_n",
        ):
            got = len(getattr(self, name))
            if got != expected:
                raise ValueError(
                    f"{name} must have length len(curriculum_stage_boundaries)+1={expected}, got {got}"
                )


def require_mars_backup(tree_cfg: TreeConfig) -> None:
    """Best-seen optimization uses MARS max-backup, not an expected-return objective."""
    if tree_cfg.backup_rule != "max":
        raise ValueError(
            f"best-seen optimization requires MARS max-backup, got {tree_cfg.backup_rule!r}"
        )
