# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
"""Masked GRPO batches, ragged distributed updates, and diagnostics."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
import torch.distributed as dist
from accelerate import Accelerator
from torch import Tensor

import llmcosolver.ssset.train.policy.loss as grpo_loss
import llmcosolver.ssset.train.policy.model as policy
from llmcosolver.ssset.config import DistConfig, LossConfig
from extremal.problems.salem_spencer.search.prompt import build_messages
from llmcosolver.ssset.train.logging import finite_float
from llmcosolver.ssset.train.tree.search import TreeNode, collect_tree_nodes

_RECENT_LIMIT = 8


@dataclass(frozen=True, slots=True)
class FlatBatchItem:
    """One assistant action span selected from the rollout tree for GRPO."""

    input_ids: Tensor
    loss_mask: Tensor
    advantage: float
    rollout_logp_old: float
    logp_old: Tensor | None = None
    imitation_weight: float = 0.0


@dataclass(frozen=True, slots=True)
class UpdateContext:
    """Prepared model/optimizer handles and loss knobs for one update call."""

    accelerator: Accelerator
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    tokenizer: Any
    loss_cfg: LossConfig
    dist_cfg: DistConfig
    micro_batch_size: int
    max_grad_norm: float


def build_flat_batch(
    tokenizer: Any, root_nodes: Sequence[TreeNode]
) -> list[FlatBatchItem]:
    """Keep finite-advantage action spans and pre-tokenize their assistant masks."""
    items: list[FlatBatchItem] = []
    for root in root_nodes:
        for node in collect_tree_nodes(root):
            if node.parent is None or (
                node.advantage is None and node.imitation_weight <= 0
            ):
                continue
            if node.noop:
                continue
            if node.advantage is not None and not math.isfinite(float(node.advantage)):
                continue
            try:
                input_ids, loss_mask = grpo_loss.build_action_token_mask(
                    tokenizer,
                    _messages_for_parent(node.parent),
                    node.sampled_action_text.strip(),
                )
            except ValueError:
                continue
            if float(loss_mask.sum().item()) <= 0.0:
                continue
            items.append(
                FlatBatchItem(
                    input_ids=input_ids.cpu(),
                    loss_mask=loss_mask.cpu(),
                    advantage=0.0 if node.forced else float(node.advantage or 0.0),
                    rollout_logp_old=float(node.logp_old),
                    imitation_weight=node.imitation_weight if node.forced else 0.0,
                )
            )
    return items


def update_policy(
    ctx: UpdateContext, items: Sequence[FlatBatchItem]
) -> dict[str, float]:
    """Attach old logprobs, run PPO epochs, and return globally averaged diagnostics."""
    if ctx.loss_cfg.imitation_coef == 0:
        items = [item for item in items if item.imitation_weight == 0]
    items = _subsample_items(
        items,
        int(ctx.loss_cfg.max_train_examples_per_rank),
        int(ctx.accelerator.process_index),
    )
    use_self_old = int(ctx.loss_cfg.ppo_epochs) == 1
    ddp_backend = not hasattr(
        ctx.model, "set_gradient_accumulation_boundary"
    ) and not bool(ctx.dist_cfg.fsdp)
    epoch_caching = (not use_self_old) and ddp_backend
    if use_self_old or epoch_caching:
        items_with_old = list(items)
    else:
        items_with_old = _attach_old_logprobs(
            ctx.accelerator, ctx.model, ctx.tokenizer, items, ctx.micro_batch_size
        )
    items_with_old.sort(key=lambda item: int(item.input_ids.shape[0]))
    batches = list(_chunks(items_with_old, max(1, int(ctx.micro_batch_size))))
    epoch_caches: list[dict[str, Tensor]] | None = (
        [{} for _ in range(len(batches))] if epoch_caching else None
    )
    global_batches = _global_max(ctx.accelerator, len(batches))
    if global_batches == 0:
        return _empty_update_metrics(ctx.accelerator, len(items_with_old))
    grpo_counts = [
        sum(int(item.loss_mask.sum()) for item in batch if item.imitation_weight == 0)
        for batch in batches
    ]
    imitation_counts = [
        sum(int(item.loss_mask.sum()) for item in batch if item.imitation_weight > 0)
        for batch in batches
    ]
    grpo_tokens = _global_sum(ctx.accelerator, sum(grpo_counts))
    imitation_tokens = _global_sum(ctx.accelerator, sum(imitation_counts))

    def scales(index: int) -> dict[str, float]:
        # Rank gradients are averaged; compensate so padding cannot dilute either objective.
        world = ctx.accelerator.num_processes
        return {
            "grpo_scale": world * grpo_counts[index] / grpo_tokens
            if grpo_tokens
            else 0.0,
            "imitation_scale": world * imitation_counts[index] / imitation_tokens
            if imitation_tokens
            else 0.0,
        }

    trainable_params = [
        param for param in ctx.model.parameters() if param.requires_grad
    ]
    diag_sums = {
        "policy_clip_fraction": 0.0,
        "policy_surrogate_loss": 0.0,
        "kl_divergence_to_base_reference": 0.0,
        "imitation_loss": 0.0,
    }
    diag_counts = {key: 0 for key in diag_sums}

    def record_diagnostics(values: dict[str, float], index: int) -> None:
        for key in diag_sums:
            count = (
                imitation_counts[index]
                if key == "imitation_loss"
                else grpo_counts[index]
            )
            diag_sums[key] += values[key] * count
            diag_counts[key] += count

    gradient_norm = 0.0
    ckpt_model = ctx.accelerator.unwrap_model(ctx.model)
    is_deepspeed = hasattr(ctx.model, "set_gradient_accumulation_boundary")
    is_fsdp = bool(ctx.dist_cfg.fsdp)
    ckpt_enabled = (
        hasattr(ckpt_model, "gradient_checkpointing_enable")
        and not is_deepspeed
        and os.environ.get("TG_GRAD_CKPT", "1").strip() != "0"
    )
    if ckpt_enabled:
        ckpt_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if is_deepspeed:
        for _epoch in range(int(ctx.loss_cfg.ppo_epochs)):
            ctx.model.train()
            ctx.optimizer.zero_grad(set_to_none=True)
            for batch_index in range(global_batches):
                if batch_index < len(batches):
                    loss, diagnostics = _microbatch_loss(
                        ctx.model,
                        ctx.tokenizer,
                        batches[batch_index],
                        ctx.loss_cfg,
                        ctx.accelerator.device,
                        use_self_old=use_self_old,
                        **scales(batch_index),
                    )
                    record_diagnostics(diagnostics, batch_index)
                else:
                    loss = _dummy_microbatch_loss(
                        ctx.model, ctx.accelerator.device, ctx.loss_cfg
                    )
                ctx.model.set_gradient_accumulation_boundary(
                    batch_index == global_batches - 1
                )
                ctx.accelerator.backward(loss)
            clipped = ctx.accelerator.clip_grad_norm_(
                trainable_params, float(ctx.max_grad_norm)
            )
            gradient_norm = finite_float(clipped)
            ctx.optimizer.step()
            ctx.optimizer.zero_grad(set_to_none=True)
    elif is_fsdp:
        for _epoch in range(int(ctx.loss_cfg.ppo_epochs)):
            ctx.model.train()
            ctx.optimizer.zero_grad(set_to_none=True)
            for batch_index in range(global_batches):
                if batch_index < len(batches):
                    loss, diagnostics = _microbatch_loss(
                        ctx.model,
                        ctx.tokenizer,
                        batches[batch_index],
                        ctx.loss_cfg,
                        ctx.accelerator.device,
                        use_self_old=use_self_old,
                        **scales(batch_index),
                    )
                    record_diagnostics(diagnostics, batch_index)
                else:
                    loss = _dummy_microbatch_loss(
                        ctx.model, ctx.accelerator.device, ctx.loss_cfg
                    )
                ctx.accelerator.backward(loss)
            clipped = ctx.accelerator.clip_grad_norm_(
                trainable_params, float(ctx.max_grad_norm)
            )
            gradient_norm = finite_float(clipped)
            ctx.optimizer.step()
            ctx.optimizer.zero_grad(set_to_none=True)
    else:
        if hasattr(ctx.model, "require_backward_grad_sync"):
            ctx.model.require_backward_grad_sync = False
        for _epoch in range(int(ctx.loss_cfg.ppo_epochs)):
            ctx.model.train()
            ctx.optimizer.zero_grad(set_to_none=True)
            for batch_index in range(global_batches):
                if batch_index < len(batches):
                    loss, diagnostics = _microbatch_loss(
                        ckpt_model,
                        ctx.tokenizer,
                        batches[batch_index],
                        ctx.loss_cfg,
                        ctx.accelerator.device,
                        use_self_old=use_self_old,
                        epoch_cache=None
                        if epoch_caches is None
                        else epoch_caches[batch_index],
                        **scales(batch_index),
                    )
                    record_diagnostics(diagnostics, batch_index)
                else:
                    loss = _zero_loss(ckpt_model, ctx.accelerator.device)
                ctx.accelerator.backward(loss)
            if ctx.accelerator.num_processes > 1:
                for param in trainable_params:
                    if param.grad is None:
                        param.grad = torch.zeros_like(param)
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad.div_(ctx.accelerator.num_processes)
            clipped = ctx.accelerator.clip_grad_norm_(
                trainable_params, float(ctx.max_grad_norm)
            )
            if not torch.isfinite(clipped).all():
                raise FloatingPointError(
                    "Non-finite global gradient; optimizer step was not applied"
                )
            gradient_norm = finite_float(clipped)
            ctx.optimizer.step()
            ctx.optimizer.zero_grad(set_to_none=True)
    if ckpt_enabled:
        ckpt_model.gradient_checkpointing_disable()
    return {
        "policy_clip_fraction": _global_average(
            ctx.accelerator,
            diag_sums["policy_clip_fraction"],
            diag_counts["policy_clip_fraction"],
        ),
        "policy_surrogate_loss": _global_average(
            ctx.accelerator,
            diag_sums["policy_surrogate_loss"],
            diag_counts["policy_surrogate_loss"],
        ),
        "kl_divergence_to_base_reference": _global_average(
            ctx.accelerator,
            diag_sums["kl_divergence_to_base_reference"],
            diag_counts["kl_divergence_to_base_reference"],
        ),
        "imitation_loss": _global_average(
            ctx.accelerator, diag_sums["imitation_loss"], diag_counts["imitation_loss"]
        ),
        "grpo_tokens_used": grpo_tokens,
        "imitation_tokens_used": imitation_tokens,
        "grpo_examples_used": _global_sum(
            ctx.accelerator,
            float(sum(item.imitation_weight == 0 for item in items_with_old)),
        ),
        "imitation_examples_used": _global_sum(
            ctx.accelerator,
            float(sum(item.imitation_weight > 0 for item in items_with_old)),
        ),
        "gradient_global_norm": _global_average(ctx.accelerator, gradient_norm, 1),
        "training_examples_used": _global_sum(
            ctx.accelerator, float(len(items_with_old))
        ),
    }


def _subsample_items(
    items: Sequence[FlatBatchItem], cap: int, process_index: int
) -> list[FlatBatchItem]:
    """Uniform-random per-rank cap on training items, preserving original order."""
    if cap <= 0 or len(items) <= cap:
        return list(items)
    rng = random.Random(len(items) * 9973 + int(process_index))
    kept_indices = sorted(rng.sample(range(len(items)), cap))
    return [items[index] for index in kept_indices]


def _attach_old_logprobs(
    accelerator: Accelerator,
    model: torch.nn.Module,
    tokenizer: Any,
    items: Sequence[FlatBatchItem],
    micro_batch_size: int,
) -> list[FlatBatchItem]:
    model.eval()
    is_deepspeed = hasattr(model, "set_gradient_accumulation_boundary")
    is_fsdp = hasattr(model, "unshard") and hasattr(model, "reshard")
    batches = list(_chunks(items, max(1, int(micro_batch_size))))
    n_forwards = (
        _global_max(accelerator, len(batches))
        if is_deepspeed or is_fsdp
        else len(batches)
    )
    attached: list[FlatBatchItem] = []
    with torch.no_grad():
        for batch_index in range(n_forwards):
            if batch_index >= len(batches):
                _dummy_forward(model, accelerator.device)
                continue
            batch = batches[batch_index]
            input_ids, loss_mask, attention_mask, _advantages, _old = _batch_tensors(
                tokenizer,
                batch,
                accelerator.device,
                require_old=False,
            )
            logp_old = policy.compute_logprobs(
                model, input_ids, loss_mask, attention_mask=attention_mask
            )
            for item, row in zip(batch, logp_old.detach().cpu(), strict=True):
                attached.append(
                    replace(item, logp_old=row[: item.input_ids.shape[0]].clone())
                )
    return attached


def _microbatch_loss(
    model: torch.nn.Module,
    tokenizer: Any,
    batch: Sequence[FlatBatchItem],
    loss_cfg: LossConfig,
    device: torch.device,
    *,
    use_self_old: bool = False,
    epoch_cache: dict[str, Tensor] | None = None,
    grpo_scale: float = 1.0,
    imitation_scale: float = 1.0,
) -> tuple[Tensor, dict[str, float]]:
    input_ids, loss_mask, attention_mask, advantages, logp_old = _batch_tensors(
        tokenizer,
        batch,
        device,
        require_old=not use_self_old and epoch_cache is None,
    )
    if float(loss_cfg.kl_coef) == 0.0:
        logp_ref = torch.zeros_like(loss_mask, dtype=torch.float32)
    elif epoch_cache is not None and "ref" in epoch_cache:
        logp_ref = epoch_cache["ref"]
    else:
        logp_ref = policy.compute_reference_logprobs(
            model, input_ids, loss_mask, attention_mask=attention_mask
        )
        if epoch_cache is not None:
            epoch_cache["ref"] = logp_ref.detach()
    logp_new = policy.compute_logprobs(
        model, input_ids, loss_mask, attention_mask=attention_mask
    )
    if epoch_cache is not None:
        cached_old = epoch_cache.get("old")
        if cached_old is None:
            old = logp_new.detach()
            epoch_cache["old"] = old
        else:
            old = cached_old
    elif use_self_old:
        old = logp_new.detach()
    else:
        old = cast(Tensor, logp_old)
    imitation_weights = torch.tensor(
        [item.imitation_weight for item in batch], device=device
    )[:, None]
    grpo_mask = loss_mask * (imitation_weights == 0)
    loss, diagnostics = grpo_loss.grpo_loss(
        logp_new,
        old,
        logp_ref,
        advantages,
        grpo_mask,
        clip_ratio=float(loss_cfg.clip_ratio),
        clip_ratio_high=float(loss_cfg.clip_ratio_high),
        kl_coef=float(loss_cfg.kl_coef),
    )
    imitation_mask = loss_mask * (imitation_weights > 0)
    imitation_loss = -grpo_loss.masked_mean(
        logp_new * imitation_weights, imitation_mask
    )
    diagnostics["imitation_loss"] = float(imitation_loss.detach().cpu())
    return (
        grpo_scale * loss + imitation_scale * loss_cfg.imitation_coef * imitation_loss,
        diagnostics,
    )


def _batch_tensors(
    tokenizer: Any,
    items: Sequence[FlatBatchItem],
    device: torch.device,
    *,
    require_old: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    if not items:
        raise ValueError("cannot batch an empty item sequence")
    max_len = max(int(item.input_ids.shape[0]) for item in items)
    pad_token_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    input_ids = torch.full((len(items), max_len), pad_token_id, dtype=torch.long)
    loss_mask = torch.zeros((len(items), max_len), dtype=torch.float32)
    attention_mask = torch.zeros((len(items), max_len), dtype=torch.long)
    logp_old = (
        torch.zeros((len(items), max_len), dtype=torch.float32) if require_old else None
    )
    for row, item in enumerate(items):
        length = int(item.input_ids.shape[0])
        input_ids[row, :length] = item.input_ids.to(dtype=torch.long)
        loss_mask[row, :length] = item.loss_mask.to(dtype=torch.float32)
        attention_mask[row, :length] = 1
        if require_old:
            if item.logp_old is None:
                raise ValueError("old logprobs must be attached before policy update")
            if logp_old is None:
                raise AssertionError("logp_old tensor should have been allocated")
            logp_old[row, :length] = item.logp_old.to(dtype=torch.float32)
    advantages = torch.tensor([item.advantage for item in items], dtype=torch.float32)
    tensors = (
        input_ids.to(device),
        loss_mask.to(device),
        attention_mask.to(device),
        advantages.to(device),
    )
    return (*tensors, logp_old.to(device) if logp_old is not None else None)


def _messages_for_parent(node: TreeNode) -> list[dict[str, str]]:
    state = node.state
    return build_messages(
        state.solver,
        turns_remaining=state.steps_remaining,
    )


def _chunks(items: Sequence[FlatBatchItem], size: int) -> Iterable[list[FlatBatchItem]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def _zero_loss(model: torch.nn.Module, device: torch.device) -> Tensor:
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        return torch.zeros((), device=device, requires_grad=True)
    total = trainable[0].sum()
    for param in trainable[1:]:
        total = total + param.sum()
    return total * 0.0


def _dummy_forward(model: torch.nn.Module, device: torch.device) -> Tensor:
    """A real one-token forward whose loss is exactly zero."""
    input_ids = torch.zeros((1, 1), dtype=torch.long, device=device)
    attention_mask = torch.ones((1, 1), dtype=torch.long, device=device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
    return logits.float().sum() * 0.0


def _dummy_microbatch_loss(
    model: torch.nn.Module, device: torch.device, loss_cfg: LossConfig
) -> Tensor:
    """Zero-valued pad for the PPO loop that mirrors a REAL micro-batch's collectives."""
    input_ids = torch.zeros((1, 2), dtype=torch.long, device=device)
    loss_mask = torch.tensor([[0, 1]], dtype=torch.long, device=device)
    attention_mask = torch.ones((1, 2), dtype=torch.long, device=device)
    if loss_cfg.kl_coef != 0:
        policy.compute_reference_logprobs(
            model, input_ids, loss_mask, attention_mask=attention_mask
        )
    logp_new = policy.compute_logprobs(
        model, input_ids, loss_mask, attention_mask=attention_mask
    )
    return logp_new.float().sum() * 0.0


def _empty_update_metrics(
    accelerator: Accelerator, local_items: int
) -> dict[str, float]:
    return {
        "policy_clip_fraction": 0.0,
        "policy_surrogate_loss": 0.0,
        "kl_divergence_to_base_reference": 0.0,
        "imitation_loss": 0.0,
        "grpo_examples_used": 0.0,
        "imitation_examples_used": 0.0,
        "grpo_tokens_used": 0.0,
        "imitation_tokens_used": 0.0,
        "gradient_global_norm": 0.0,
        "training_examples_used": _global_sum(accelerator, float(local_items)),
    }


def _global_max(accelerator: Accelerator, value: int) -> int:
    local = torch.tensor([int(value)], device=accelerator.device, dtype=torch.long)
    gathered = accelerator.gather(local)
    return int(gathered.detach().cpu().max().item())


def _global_sum(accelerator: Accelerator, value: float) -> float:
    local = torch.tensor([float(value)], device=accelerator.device, dtype=torch.float32)
    gathered = accelerator.gather(local)
    return float(gathered.detach().cpu().sum().item())


def _global_average(
    accelerator: Accelerator, local_sum: float, local_count: int
) -> float:
    local = torch.tensor(
        [float(local_sum), float(local_count)], device=accelerator.device
    )
    gathered = accelerator.gather(local).detach().cpu().reshape(-1, 2)
    total = float(gathered[:, 0].sum().item())
    count = float(gathered[:, 1].sum().item())
    if count <= 0.0:
        return 0.0
    return total / count
