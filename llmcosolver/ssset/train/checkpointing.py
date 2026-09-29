# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportAny=false, reportExplicitAny=false
"""Synchronized LoRA and optimizer persistence; base weights are reloaded."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    set_optimizer_state_dict,
)

import llmcosolver.ssset.train.policy.model as policy
from llmcosolver.ssset.config import SEARCH_PROTOCOL, DistConfig


@dataclass(frozen=True, slots=True)
class CheckpointContext:
    """Handles required for synchronized checkpoint saves."""

    accelerator: Accelerator
    model: Any
    tokenizer: Any
    dist_cfg: DistConfig
    optimizer: Any = None


def save_lora_adapter(ctx: CheckpointContext, checkpoint_dir: Path) -> Path:
    """Save the active LoRA adapter from the unwrapped model on the main process."""
    adapter_dir = checkpoint_dir / "lora_adapter"
    unwrapped = ctx.accelerator.unwrap_model(ctx.model)
    ctx.accelerator.wait_for_everyone()
    with policy.gathered_params(unwrapped, ctx.dist_cfg):
        if ctx.accelerator.is_main_process:
            adapter_dir.mkdir(parents=True, exist_ok=True)
            _save_adapter_pretrained(unwrapped, ctx.tokenizer, adapter_dir)
            ctx.tokenizer.save_pretrained(adapter_dir)
            print(f"Saved LoRA adapter to {adapter_dir}", flush=True)
    ctx.accelerator.wait_for_everyone()
    return adapter_dir


def prune_old_checkpoints(
    ctx: CheckpointContext, output_dir: Path, prefix: str, keep: int
) -> None:
    """Rotation: keep only the newest ``keep`` ``{prefix}<digits>`` checkpoint dirs."""
    if keep <= 0:
        return
    ctx.accelerator.wait_for_everyone()
    if ctx.accelerator.is_main_process and output_dir.exists():
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
        matches: list[tuple[int, Path]] = []
        for entry in output_dir.iterdir():
            match = pattern.match(entry.name)
            if entry.is_dir() and match is not None:
                matches.append((int(match.group(1)), entry))
        for _, stale in sorted(matches)[:-keep]:
            shutil.rmtree(stale, ignore_errors=True)
            print(f"Rotated checkpoints: removed {stale}", flush=True)
    ctx.accelerator.wait_for_everyone()


def merge_and_save_hf(
    ctx: CheckpointContext, out_dir: Path, max_shard_size: str
) -> Path:
    """Gather, save the adapter, merge LoRA into the base model, and write HF weights."""
    unwrapped = ctx.accelerator.unwrap_model(ctx.model)
    ctx.accelerator.wait_for_everyone()
    with policy.gathered_params(unwrapped, ctx.dist_cfg):
        if ctx.accelerator.is_main_process:
            out_dir.mkdir(parents=True, exist_ok=True)
            adapter_dir = out_dir / "lora_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            _save_adapter_pretrained(unwrapped, ctx.tokenizer, adapter_dir)
            ctx.tokenizer.save_pretrained(adapter_dir)
            print(f"Merging LoRA adapter into HF model at {out_dir}", flush=True)
            merged_model = unwrapped.merge_and_unload()
            if hasattr(merged_model, "config"):
                merged_model.config.use_cache = True
                if hasattr(merged_model.config, "text_config"):
                    merged_model.config.text_config.use_cache = True
            merged_model.save_pretrained(
                out_dir,
                safe_serialization=True,
                max_shard_size=max_shard_size,
            )
            ctx.tokenizer.save_pretrained(out_dir)
            source = Path(getattr(merged_model.config, "_name_or_path", ""))
            for name in ("processor_config.json", "preprocessor_config.json"):
                if (source / name).is_file():
                    shutil.copy2(source / name, out_dir / name)
            print(f"Saved merged HF model to {out_dir}", flush=True)
    ctx.accelerator.wait_for_everyone()
    return out_dir


def save_resume_state(ctx: CheckpointContext, output_dir: Path, step: int) -> Path:
    """Save a tiny, world-size-portable resume checkpoint: the LoRA adapter + AdamW optimizer state + step."""
    canonical = output_dir / "resume_state"
    staging = output_dir / "resume_state.tmp"
    previous = output_dir / "resume_state.previous"
    unwrapped = ctx.accelerator.unwrap_model(ctx.model)
    ctx.accelerator.wait_for_everyone()
    if ctx.accelerator.is_main_process and staging.exists():
        shutil.rmtree(staging)
    ctx.accelerator.wait_for_everyone()
    with policy.gathered_params(unwrapped, ctx.dist_cfg):
        if ctx.accelerator.is_main_process:
            adapter_dir = staging / "lora_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            _save_adapter_pretrained(unwrapped, ctx.tokenizer, adapter_dir)
            ctx.tokenizer.save_pretrained(adapter_dir)
            if ctx.optimizer is not None:
                optimizer_state = _portable_optimizer_state_dict(ctx)
                if optimizer_state is not None:
                    print(
                        f"Saving optimizer state for resume @ step {step}", flush=True
                    )
                    torch.save(optimizer_state, staging / "optimizer.pt")
                    print(f"Saved optimizer state for resume @ step {step}", flush=True)
            (staging / "train_step.json").write_text(
                json.dumps(
                    {
                        "step": int(step),
                        "search_protocol": SEARCH_PROTOCOL,
                        "world_size": int(ctx.accelerator.num_processes),
                        "backend": _resume_backend_tag(ctx.dist_cfg),
                        "trainable_dtypes": sorted(
                            {
                                str(p.dtype)
                                for p in unwrapped.parameters()
                                if p.requires_grad
                            }
                        ),
                        "optimizer_resume": ctx.dist_cfg.zero_stage != 3
                        and not ctx.dist_cfg.fsdp,
                    }
                )
            )
            if canonical.exists():
                if previous.exists():
                    shutil.rmtree(previous)
                canonical.rename(previous)
            staging.rename(canonical)
            print(
                f"Saved resume state (LoRA adapter + optimizer) @ step {step} -> {canonical}",
                flush=True,
            )
    ctx.accelerator.wait_for_everyone()
    return canonical


def load_resume_state(ctx: CheckpointContext, output_dir: Path) -> int:
    """Restore the LoRA adapter weights + optimizer state + step from a prior LoRA-only ``resume_state`` (the frozen base is already loaded from ``--model_path``)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    canonical = (
        output_dir
        if (output_dir / "train_step.json").is_file()
        else output_dir / "resume_state"
    )
    if (
        not (canonical / "train_step.json").exists()
        and (output_dir / "resume_state.previous/train_step.json").exists()
    ):
        canonical = output_dir / "resume_state.previous"
    step_file = canonical / "train_step.json"
    if not step_file.exists():
        return 0
    unwrapped = ctx.accelerator.unwrap_model(ctx.model)
    adapter_file = canonical / "lora_adapter" / "adapter_model.safetensors"
    with policy.gathered_params(unwrapped, ctx.dist_cfg):
        adapter_sd = load_file(str(adapter_file))
        set_peft_model_state_dict(unwrapped, adapter_sd, adapter_name="default")
    opt_path = canonical / "optimizer.pt"
    if ctx.optimizer is not None and opt_path.exists():
        if ctx.dist_cfg.zero_stage == 3:
            raise ValueError(
                "Rank-0-only ZeRO optimizer snapshots cannot be resumed safely; use a universal checkpoint."
            )
        optimizer_state = torch.load(str(opt_path), map_location="cpu")
        if ctx.dist_cfg.fsdp:
            set_optimizer_state_dict(
                ctx.model,
                ctx.optimizer,
                optim_state_dict=optimizer_state,
                options=StateDictOptions(
                    full_state_dict=True, cpu_offload=True, ignore_frozen_params=True
                ),
            )
        else:
            ctx.optimizer.load_state_dict(optimizer_state)
    elif ctx.optimizer is not None and ctx.dist_cfg.fsdp:
        print(
            "Resuming FSDP from adapter + step only; optimizer state is reinitialized for portability.",
            flush=True,
        )
    metadata = json.loads(step_file.read_text())
    step = int(metadata["step"])
    if metadata.get("search_protocol") != SEARCH_PROTOCOL:
        print(
            f"Resuming weights from a different search protocol; active protocol={SEARCH_PROTOCOL}",
            flush=True,
        )
    print(
        f"Resumed (LoRA adapter + optimizer) from {canonical} @ completed step {step}",
        flush=True,
    )
    return step


def enable_universal_load(accelerator: Accelerator, output_dir: Path) -> bool:
    """Turn on DeepSpeed universal-checkpoint loading BEFORE ``accelerator.prepare()``."""
    if not (output_dir / "universal_tag.json").exists():
        return False
    plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if plugin is None:
        return False
    plugin.deepspeed_config.setdefault("checkpoint", {})["load_universal"] = True
    return True


def save_universal_resume_state(
    ctx: CheckpointContext, output_dir: Path, step: int
) -> Path:
    """Cross-GPU-count resume: DeepSpeed LoRA-only native save + ``ds_to_universal`` convert."""
    tag = f"step_{step:06d}"
    ds_dir = output_dir / "ds_ckpt"
    universal_dir = output_dir / "universal"
    ctx.model.save_checkpoint(str(ds_dir), tag=tag, exclude_frozen_parameters=True)
    ctx.accelerator.wait_for_everyone()
    if ctx.accelerator.is_main_process:
        if universal_dir.exists():
            shutil.rmtree(universal_dir)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "deepspeed.checkpoint.ds_to_universal",
                "--input_folder",
                str(ds_dir / tag),
                "--output_folder",
                str(universal_dir / tag),
            ],
            check=True,
        )
        (output_dir / "universal_tag.json").write_text(
            json.dumps(
                {
                    "tag": tag,
                    "step": int(step),
                    "saved_world_size": int(ctx.accelerator.num_processes),
                }
            )
        )
        shutil.rmtree(ds_dir, ignore_errors=True)
        print(
            f"Saved UNIVERSAL resume state (weights + optimizer) @ step {step} -> {universal_dir}",
            flush=True,
        )
    ctx.accelerator.wait_for_everyone()
    return universal_dir


def load_universal_resume_state(ctx: CheckpointContext, output_dir: Path) -> int:
    """Load a universal checkpoint (weights + optimizer) onto ANY GPU count."""
    tag_file = output_dir / "universal_tag.json"
    universal_dir = output_dir / "universal"
    if not tag_file.exists() or not universal_dir.exists():
        return 0
    meta = json.loads(tag_file.read_text())
    ctx.model.load_checkpoint(
        str(universal_dir),
        tag=str(meta["tag"]),
        load_optimizer_states=True,
        load_module_strict=False,
    )
    step = int(meta["step"])
    print(
        f"Resumed UNIVERSAL checkpoint (weights + optimizer; saved on "
        f"{meta.get('saved_world_size')} GPUs -> now {ctx.accelerator.num_processes}) @ step {step}",
        flush=True,
    )
    return step


def _portable_optimizer_state_dict(ctx: CheckpointContext) -> Any:
    if ctx.optimizer is None:
        return None
    if ctx.dist_cfg.fsdp:
        return None
    if ctx.dist_cfg.zero_stage == 3:
        print(
            "ZeRO-3 adapter-only save; use --universal_ckpt to preserve optimizer shards.",
            flush=True,
        )
        return None
    return ctx.optimizer.state_dict()


def _resume_backend_tag(dist_cfg: DistConfig) -> str:
    if dist_cfg.fsdp:
        return "fsdp"
    if dist_cfg.zero_stage == 3:
        return "zero3"
    return "ddp"


def _save_adapter_pretrained(model: Any, tokenizer: Any, adapter_dir: Path) -> None:
    lora_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if "lora_" in key
    }
    model.save_pretrained(adapter_dir, state_dict=lora_state, safe_serialization=True)
