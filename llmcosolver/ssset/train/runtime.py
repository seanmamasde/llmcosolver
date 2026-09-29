"""Shared trainer-only config dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path("data/roots.parquet")
DEFAULT_SFT_DATA = Path("data/rules/train.parquet")
DEFAULT_OUTPUT_DIR = Path("outputs/rl")
DEFAULT_LOG_DIR = Path("logs")
DEFAULT_SEED = 1729
DEFAULT_MAX_GRAD_NORM = 1.0
DEFAULT_MAX_SHARD_SIZE = "5GB"


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Trainer-only knobs that do not belong in model/tree/loss config."""

    manifest_path: Path = DEFAULT_MANIFEST
    sft_data_path: Path = DEFAULT_SFT_DATA
    output_dir: Path = DEFAULT_OUTPUT_DIR
    log_jsonl_path: Path | None = None
    run_name: str = "tree-grpo"
    seed: int = DEFAULT_SEED
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    merge_final: bool = True
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE
    save_total_limit: int = 0
    wandb_enabled: bool = False
    resume: bool = True
    resume_from: Path | None = None
    universal_ckpt: bool = False
    use_vllm: bool = False
    vllm_max_model_len: int = 4096
    vllm_kv_cache_gib: float = 2.0
    vllm_gpu_memory_utilization: float = 0.88
    repair_manifest: Path | None = None
    repair_examples_per_rank: int = 64
    repair_origin_step: int = 690
    repair_warmup_until: int = 730
    repair_coef: float = 1.0
    repair_length_cap: int | None = None
    root_action_horizon: int | None = None
    stop_file: Path | None = None

    def __post_init__(self) -> None:
        import math

        if self.root_action_horizon is not None and self.root_action_horizon < 1:
            raise ValueError("root_action_horizon must be positive")
        if self.repair_length_cap is not None and self.repair_length_cap < 1:
            raise ValueError("repair_length_cap must be positive")
        if self.repair_manifest is not None:
            if (
                self.repair_examples_per_rank < 1
                or not math.isfinite(self.repair_coef)
                or self.repair_coef <= 0
            ):
                raise ValueError(
                    "repair IL needs positive example count and finite positive coefficient"
                )
            if (
                self.repair_origin_step < 0
                or self.repair_warmup_until < self.repair_origin_step
            ):
                raise ValueError("invalid repair curriculum/warmup bounds")

    def resolved_log_path(self) -> Path:
        """Return the jsonl path used by the main process."""
        if self.log_jsonl_path is not None:
            return self.log_jsonl_path
        return DEFAULT_LOG_DIR / f"{self.run_name}.jsonl"


def configure_deepspeed_micro_batch(accelerator: Any, micro_batch_size: int) -> None:
    """Set ``train_micro_batch_size_per_gpu`` before ``accelerator.prepare()``."""
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if plugin is None:
        return
    plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = int(micro_batch_size)
