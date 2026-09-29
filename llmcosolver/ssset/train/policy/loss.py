"""Causal action-token masks, reference log-probabilities, and clipped losses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol, SupportsInt, cast

import torch
from torch import Tensor

from extremal.problems.salem_spencer.search.chat import render_chat

__all__ = [
    "build_action_token_mask",
    "clipped_surrogate",
    "compute_logprobs",
    "compute_reference_logprobs",
    "grpo_loss",
    "k3_kl",
    "masked_loss_terms",
    "masked_mean",
]


class ChatTokenizer(Protocol):
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str: ...
    def __call__(
        self,
        text: str,
        *,
        truncation: bool,
        padding: bool,
    ) -> Mapping[str, object]: ...


def build_action_token_mask(
    tokenizer: ChatTokenizer,
    messages: Sequence[Mapping[str, str]],
    action_json_text: str,
) -> tuple[Tensor, Tensor]:
    """Tokenize one chat turn and mask only the assistant action JSON tokens."""
    prompt_messages = _copy_messages(messages)
    full_messages = [
        *prompt_messages,
        {"role": "assistant", "content": action_json_text},
    ]
    full_text = render_chat(
        tokenizer, full_messages, add_generation_prompt=False, enable_thinking=False
    )
    prompt_prefix_text = render_chat(
        tokenizer, prompt_messages, add_generation_prompt=True, enable_thinking=False
    )
    if not full_text.startswith(prompt_prefix_text):
        action_at = full_text.rfind(action_json_text)
        terminator = (
            full_text[action_at + len(action_json_text) :] if action_at >= 0 else ""
        )
        full_text = prompt_prefix_text + action_json_text + terminator
    prompt_action_text = prompt_prefix_text + action_json_text
    full_ids = _encode_text(tokenizer, full_text)
    prompt_prefix_ids = _encode_text(tokenizer, prompt_prefix_text)
    prompt_action_ids = _encode_text(tokenizer, prompt_action_text)
    if not _is_prefix(prompt_prefix_ids, full_ids):
        raise ValueError(
            "generation prompt prefix is not a token prefix of the full chat; check "
            "chat-template flags and assistant-prefix semantics"
        )
    if not _is_prefix(prompt_action_ids, full_ids):
        raise ValueError(
            "prompt plus action JSON is not a token prefix of the full chat; the "
            "action span cannot be isolated safely"
        )
    if len(prompt_action_ids) < len(prompt_prefix_ids):
        raise ValueError("prompt plus action tokenization is shorter than the prompt")
    input_ids = torch.tensor(full_ids, dtype=torch.long)
    loss_mask = torch.zeros(len(full_ids), dtype=torch.float32)
    loss_mask[len(prompt_prefix_ids) : len(prompt_action_ids)] = 1.0
    return input_ids, loss_mask


def compute_logprobs(
    model: torch.nn.Module,
    input_ids: Tensor,
    loss_mask: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Return per-token causal log-probabilities aligned to ``input_ids``."""
    batched_input_ids, squeeze = _ensure_2d(input_ids)
    batched_loss_mask, _ = _ensure_2d(loss_mask)
    batched_input_ids = batched_input_ids.to(dtype=torch.long)
    batched_loss_mask = batched_loss_mask.to(device=batched_input_ids.device)
    if batched_input_ids.shape != batched_loss_mask.shape:
        raise ValueError(
            f"input_ids and loss_mask must have the same shape, got "
            f"{tuple(batched_input_ids.shape)} and {tuple(batched_loss_mask.shape)}"
        )
    if batched_input_ids.shape[1] == 0:
        raise ValueError("input_ids must contain at least one token")
    if torch.any(batched_loss_mask[:, 0] != 0):
        raise ValueError(
            "loss_mask cannot include position 0 because it has no causal logprob"
        )
    with torch.autocast(
        device_type=batched_input_ids.device.type,
        dtype=torch.bfloat16,
        enabled=batched_input_ids.is_cuda
        and getattr(model, "dtype", None) == torch.bfloat16,
    ):
        if attention_mask is None:
            outputs = model(input_ids=batched_input_ids)
        else:
            outputs = model(
                input_ids=batched_input_ids,
                attention_mask=attention_mask.to(device=batched_input_ids.device),
            )
    logits = _extract_logits(outputs)
    if logits.ndim != 3:
        raise ValueError(
            f"model logits must be rank-3, got shape {tuple(logits.shape)}"
        )
    if logits.shape[:2] != batched_input_ids.shape:
        raise ValueError(
            f"model logits batch/sequence shape must match input_ids, got "
            f"{tuple(logits.shape[:2])} and {tuple(batched_input_ids.shape)}"
        )
    shifted_targets = batched_input_ids[:, 1:]
    shifted_mask = batched_loss_mask[:, 1:] > 0
    per_token_logprobs = torch.zeros(
        batched_input_ids.shape,
        dtype=torch.float32,
        device=batched_input_ids.device,
    )
    rows, cols = shifted_mask.nonzero(as_tuple=True)
    selected_logits = logits[:, :-1, :][rows, cols, :].float()
    selected_logprobs = torch.log_softmax(selected_logits, dim=-1)
    selected_token_logprobs = selected_logprobs.gather(
        dim=-1,
        index=shifted_targets[rows, cols].unsqueeze(-1),
    ).squeeze(-1)
    token_scatter = torch.zeros(
        shifted_targets.shape,
        dtype=selected_token_logprobs.dtype,
        device=batched_input_ids.device,
    )
    token_scatter[rows, cols] = selected_token_logprobs
    per_token_logprobs[:, 1:] = token_scatter
    per_token_logprobs = per_token_logprobs * batched_loss_mask.to(
        dtype=per_token_logprobs.dtype
    )
    return per_token_logprobs.squeeze(0) if squeeze else per_token_logprobs


def compute_reference_logprobs(
    model: torch.nn.Module,
    input_ids: Tensor,
    loss_mask: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Compute frozen-reference logprobs with gradients off and adapter disabled."""
    disable_adapter = getattr(model, "disable_adapter", None)
    if not callable(disable_adapter):
        inner = getattr(model, "module", None)
        candidate = (
            getattr(inner, "disable_adapter", None) if inner is not None else None
        )
        disable_adapter = candidate if callable(candidate) else None
    adapter_context: AbstractContextManager[object]
    if callable(disable_adapter):
        adapter_context = cast(AbstractContextManager[object], disable_adapter())
    else:
        adapter_context = nullcontext()
    with torch.no_grad(), adapter_context:
        return compute_logprobs(
            model, input_ids, loss_mask, attention_mask=attention_mask
        )


def clipped_surrogate(
    logp_new: Tensor,
    logp_old: Tensor,
    advantage: Tensor | float,
    clip_ratio: float,
    clip_ratio_high: float | None = None,
) -> Tensor:
    """Return ``min(ratio*A, clipped_ratio*A)`` token-wise."""
    if clip_ratio < 0:
        raise ValueError(f"clip_ratio must be nonnegative, got {clip_ratio}")
    high = clip_ratio if clip_ratio_high is None else clip_ratio_high
    if high < 0:
        raise ValueError(f"clip_ratio_high must be nonnegative, got {high}")
    new_logp, old_logp = cast(
        tuple[Tensor, Tensor], torch.broadcast_tensors(logp_new, logp_old)
    )
    advantage_tensor = _expand_advantage(advantage, new_logp)
    ratio = torch.exp(new_logp - old_logp)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + high)
    return torch.minimum(ratio * advantage_tensor, clipped_ratio * advantage_tensor)


def k3_kl(logp_new: Tensor, logp_ref: Tensor) -> Tensor:
    """Low-variance k3 KL estimator: ``exp(d) - d - 1``."""
    new_logp, ref_logp = cast(
        tuple[Tensor, Tensor], torch.broadcast_tensors(logp_new, logp_ref)
    )
    d = ref_logp - new_logp
    return torch.exp(d) - d - 1.0


def masked_loss_terms(
    logp_new: Tensor,
    logp_old: Tensor,
    logp_ref: Tensor,
    advantage: Tensor | float,
    loss_mask: Tensor,
    clip_ratio: float,
    clip_ratio_high: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Return masked per-token surrogate and k3-KL terms."""
    new_logp, old_logp, ref_logp = cast(
        tuple[Tensor, Tensor, Tensor],
        torch.broadcast_tensors(logp_new, logp_old, logp_ref),
    )
    mask = _mask_like(loss_mask, new_logp)
    surrogate = clipped_surrogate(
        new_logp, old_logp, advantage, clip_ratio, clip_ratio_high
    )
    kl = k3_kl(new_logp, ref_logp)
    return surrogate * mask, kl * mask


def masked_mean(values: Tensor, loss_mask: Tensor) -> Tensor:
    """Mean over masked tokens without diluting by prompt or padding tokens."""
    mask = _mask_like(loss_mask, values)
    masked_values = values * mask
    denominator = mask.sum()
    if denominator.item() == 0:
        return masked_values.sum() * 0.0
    return masked_values.sum() / denominator


def grpo_loss(
    logp_new: Tensor,
    logp_old: Tensor,
    logp_ref: Tensor,
    advantage: Tensor | float,
    loss_mask: Tensor,
    *,
    clip_ratio: float,
    kl_coef: float,
    clip_ratio_high: float | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Return masked GRPO loss and diagnostics."""
    high = clip_ratio if clip_ratio_high is None else clip_ratio_high
    new_logp, old_logp, ref_logp = cast(
        tuple[Tensor, Tensor, Tensor],
        torch.broadcast_tensors(logp_new, logp_old, logp_ref),
    )
    mask = _mask_like(loss_mask, new_logp)
    surrogate_terms = (
        clipped_surrogate(new_logp, old_logp, advantage, clip_ratio, high) * mask
    )
    kl_terms = (
        k3_kl(new_logp, ref_logp) * mask if kl_coef != 0 else torch.zeros_like(new_logp)
    )
    denominator = mask.sum()
    if denominator.item() == 0:
        surrogate_mean = surrogate_terms.sum() * 0.0
        kl_mean = kl_terms.sum() * 0.0
        clip_fraction = 0.0
    else:
        surrogate_mean = surrogate_terms.sum() / denominator
        kl_mean = kl_terms.sum() / denominator
        ratio = torch.exp(new_logp - old_logp)
        clipped = ((ratio < 1.0 - clip_ratio) | (ratio > 1.0 + high)).to(
            dtype=mask.dtype
        )
        clip_fraction = float(
            ((clipped * mask).sum() / denominator).detach().cpu().item()
        )
    policy_surrogate_loss = -surrogate_mean
    loss = policy_surrogate_loss + float(kl_coef) * kl_mean
    diagnostics = {
        "policy_clip_fraction": clip_fraction,
        "policy_surrogate_loss": float(policy_surrogate_loss.detach().cpu().item()),
        "kl_divergence_to_base_reference": float(kl_mean.detach().cpu().item()),
    }
    return loss, diagnostics


def _copy_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    copied: list[dict[str, str]] = []
    for message in messages:
        copied.append(
            {"role": str(message["role"]), "content": str(message["content"])}
        )
    return copied


def _encode_text(tokenizer: ChatTokenizer, text: str) -> list[int]:
    encoded = tokenizer(text, truncation=False, padding=False)
    input_ids_obj = encoded["input_ids"]
    if isinstance(input_ids_obj, Tensor):
        tensor_ids = input_ids_obj.detach().cpu()
        if tensor_ids.ndim == 1:
            return [int(token_id) for token_id in tensor_ids.tolist()]
        if tensor_ids.ndim == 2 and tensor_ids.shape[0] == 1:
            return [int(token_id) for token_id in tensor_ids[0].tolist()]
        raise ValueError(
            f"expected one tokenized sequence, got tensor {tuple(tensor_ids.shape)}"
        )
    if not isinstance(input_ids_obj, Sequence) or isinstance(input_ids_obj, str):
        raise TypeError("tokenizer output input_ids must be a sequence or tensor")
    input_ids_sequence = list(input_ids_obj)
    if input_ids_sequence and isinstance(input_ids_sequence[0], Sequence):
        if len(input_ids_sequence) != 1:
            raise ValueError("expected a single tokenized sequence")
        nested = input_ids_sequence[0]
        if isinstance(nested, str):
            raise TypeError("token IDs must be integers, not strings")
        return _coerce_token_ids(cast(Sequence[object], nested))
    return _coerce_token_ids(input_ids_sequence)


def _coerce_token_ids(token_ids: Sequence[object]) -> list[int]:
    coerced: list[int] = []
    for token_id in token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, SupportsInt):
            raise TypeError(f"token ID must be int-like, got {type(token_id).__name__}")
        coerced.append(int(token_id))
    return coerced


def _is_prefix(prefix: Sequence[int], full: Sequence[int]) -> bool:
    return len(prefix) <= len(full) and list(full[: len(prefix)]) == list(prefix)


def _ensure_2d(tensor: Tensor) -> tuple[Tensor, bool]:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0), True
    if tensor.ndim == 2:
        return tensor, False
    raise ValueError(
        f"expected rank-1 or rank-2 tensor, got shape {tuple(tensor.shape)}"
    )


def _extract_logits(outputs: object) -> Tensor:
    logits = getattr(outputs, "logits", None)
    if isinstance(logits, Tensor):
        return logits
    if isinstance(outputs, tuple) and outputs:
        first = outputs[0]
        if isinstance(first, Tensor):
            return first
    raise TypeError("model output must expose a logits tensor")


def _expand_advantage(advantage: Tensor | float, target: Tensor) -> Tensor:
    advantage_tensor = torch.as_tensor(
        advantage,
        dtype=target.dtype,
        device=target.device,
    )
    if (
        target.ndim >= 2
        and advantage_tensor.ndim == 1
        and advantage_tensor.shape[0] == target.shape[0]
    ):
        while advantage_tensor.ndim < target.ndim:
            advantage_tensor = advantage_tensor.unsqueeze(-1)
    return torch.broadcast_to(advantage_tensor, target.shape)


def _mask_like(loss_mask: Tensor, target: Tensor) -> Tensor:
    mask = loss_mask.to(device=target.device, dtype=target.dtype)
    return torch.broadcast_to(mask, target.shape)
