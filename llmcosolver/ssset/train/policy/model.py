# pyright: reportMissingImports=false, reportMissingModuleSource=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportAny=false, reportExplicitAny=false, reportAttributeAccessIssue=false
"""HF/PEFT model loading, one-action generation, and sharded parameter access."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, assert_never

from llmcosolver.ssset.config import DistConfig, RolloutConfig, TrainConfig
from extremal.problems.salem_spencer.search.action import (
    Action,
    ParseError,
    parse_action_json,
)
from llmcosolver.ssset.train.policy.loss import (
    compute_logprobs,
    compute_reference_logprobs,
)

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "GenSample",
    "compute_logprobs",
    "compute_reference_logprobs",
    "gathered_params",
    "generate_actions",
    "load_policy",
]

_ZERO_STAGE_SHARDED = 3


@dataclass(frozen=True, slots=True)
class GenSample:
    """One sampled one-move completion with its summed per-sequence log-prob."""

    text: str
    logp_old: float
    action: Action | None
    parse_error: str | None


def load_policy(train_cfg: TrainConfig) -> tuple[Any, Any]:
    """Load the base causal LM, inject a LoRA adapter, and return ``(model, tokenizer)``."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    model_config = AutoConfig.from_pretrained(
        train_cfg.model_path, trust_remote_code=True
    )
    model_type = str(getattr(model_config, "model_type", ""))
    if model_type == "gemma4":
        from transformers import Gemma4ForConditionalGeneration

        from llmcosolver.ssset.train.policy.moe import patch_gemma4_experts

        patch_gemma4_experts()
        base_model = Gemma4ForConditionalGeneration.from_pretrained(
            train_cfg.model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        target_modules: Any = (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            train_cfg.model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        target_modules = list(train_cfg.target_modules)
    lora_config = LoraConfig(
        r=int(train_cfg.lora_r),
        lora_alpha=int(train_cfg.lora_alpha),
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    # Keep trainable adapters in FP32 so small Adam updates are not rounded away.
    model = get_peft_model(base_model, lora_config, autocast_adapter_dtype=True)
    import os

    if (
        model_type == "gemma4"
        and os.environ.get("TG_TORCH_COMPILE", "0").strip() == "1"
    ):
        for layer in model.base_model.model.model.language_model.layers:
            layer.forward = torch.compile(layer.forward, dynamic=True)
        print("[policy] TG_TORCH_COMPILE=1: compiled 30 decoder layers", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        train_cfg.model_path, trust_remote_code=True
    )
    _ensure_padding_token(tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return model, tokenizer


def generate_actions(
    model: Any,
    tokenizer: Any,
    message_lists: list[list[dict[str, str]]],
    k: int,
    rollout_cfg: RolloutConfig,
) -> list[list[GenSample]]:
    """Sample ``k`` one-move completions per chat in ``message_lists``."""
    import torch

    if not message_lists:
        return []
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if hasattr(model, "eval"):
        model.eval()
    prompts = [
        _prompt_text(tokenizer, messages, rollout_cfg) for messages in message_lists
    ]
    encoded, input_length = _tokenize_prompts(tokenizer, prompts, _model_device(model))
    pad_token_id = _pad_token_id(tokenizer)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    do_sample = rollout_cfg.temperature > 0.0
    generate_kwargs: dict[str, Any] = {
        **encoded,
        "max_new_tokens": int(rollout_cfg.max_new_tokens),
        "do_sample": do_sample,
        "temperature": float(rollout_cfg.temperature) if do_sample else 1.0,
        "top_p": float(rollout_cfg.top_p),
        "top_k": 0,
        "pad_token_id": pad_token_id,
        "use_cache": True,
        "num_return_sequences": int(k),
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    if eos_token_id is not None:
        generate_kwargs["eos_token_id"] = int(eos_token_id)
    cache_was = getattr(getattr(model, "config", None), "use_cache", None)
    if hasattr(model, "config"):
        model.config.use_cache = True
    try:
        with torch.no_grad():
            generated = model.generate(**generate_kwargs)
    finally:
        if cache_was is not None and hasattr(model, "config"):
            model.config.use_cache = cache_was
    sequences = generated.sequences.detach().cpu()
    scores = generated.scores
    results: list[list[GenSample]] = []
    for prompt_index in range(len(message_lists)):
        samples: list[GenSample] = []
        for sample_index in range(int(k)):
            row_index = prompt_index * int(k) + sample_index
            if row_index >= sequences.shape[0]:
                break
            generated_ids = sequences[row_index, input_length:]
            decoded_ids = _trim_decoded_ids(generated_ids, pad_token_id, eos_token_id)
            text = tokenizer.decode(decoded_ids, skip_special_tokens=True).strip()
            logp_old = _sequence_logp(
                scores, row_index, generated_ids, pad_token_id, eos_token_id
            )
            samples.append(_to_gen_sample(text, logp_old))
        results.append(samples)
    return results


@contextmanager
def gathered_params(model: Any, dist_cfg: DistConfig) -> Iterator[None]:
    """Gather sharded parameters for the duration of the block under ZeRO-3."""
    if dist_cfg.zero_stage == _ZERO_STAGE_SHARDED:
        import deepspeed

        with deepspeed.zero.GatheredParameters(list(model.parameters()), enabled=True):
            yield
    elif dist_cfg.fsdp and hasattr(model, "unshard") and hasattr(model, "reshard"):
        model.unshard()
        try:
            yield
        finally:
            model.reshard()
    else:
        with contextlib.nullcontext():
            yield


def _to_gen_sample(text: str, logp_old: float) -> GenSample:
    parsed = parse_action_json(text)
    match parsed:
        case Action():
            return GenSample(
                text=text, logp_old=logp_old, action=parsed, parse_error=None
            )
        case ParseError(reason=reason):
            return GenSample(
                text=text, logp_old=logp_old, action=None, parse_error=reason
            )
        case unreachable:
            assert_never(unreachable)


def _prompt_text(
    tokenizer: Any, messages: list[dict[str, str]], rollout_cfg: RolloutConfig
) -> str:
    from extremal.problems.salem_spencer.search.chat import render_chat

    return render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        enable_thinking=bool(rollout_cfg.enable_thinking),
    )


def _tokenize_prompts(
    tokenizer: Any, prompts: list[str], device: Any
) -> tuple[Mapping[str, Tensor], int]:
    """Left-pad-tokenize ``prompts`` onto ``device`` and report the padded prompt length."""
    _ensure_padding_token(tokenizer)
    old_padding_side = getattr(tokenizer, "padding_side", None)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    try:
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    finally:
        if old_padding_side is not None and hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = old_padding_side
    input_length = int(encoded["input_ids"].shape[1])
    if hasattr(encoded, "to"):
        return encoded.to(device), input_length
    moved: dict[str, Tensor] = {}
    for key, value in encoded.items():
        moved[key] = value.to(device) if hasattr(value, "to") else value
    return moved, input_length


def _ensure_padding_token(tokenizer: Any) -> None:
    if getattr(tokenizer, "pad_token_id", None) is not None:
        return
    eos_token = getattr(tokenizer, "eos_token", None)
    if eos_token is not None and hasattr(tokenizer, "pad_token"):
        tokenizer.pad_token = eos_token
        return
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None and hasattr(tokenizer, "pad_token_id"):
        tokenizer.pad_token_id = eos_token_id


def _model_device(model: Any) -> Any:
    import torch

    device = getattr(model, "device", None)
    if device is not None:
        return device
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        first_param = next(parameters(), None)
        if first_param is not None:
            return first_param.device
    return torch.device("cpu")


def _pad_token_id(tokenizer: Any) -> int:
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        return int(pad_token_id)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is not None:
        return int(eos_token_id)
    return 0


def _trim_decoded_ids(
    generated_ids: Tensor, pad_token_id: int, eos_token_id: int | None
) -> Tensor:
    stop = int(generated_ids.shape[0])
    for index, raw_token_id in enumerate(generated_ids.tolist()):
        token_id = int(raw_token_id)
        if token_id == pad_token_id or (
            eos_token_id is not None and token_id == int(eos_token_id)
        ):
            stop = index
            break
    return generated_ids[:stop]


def _sequence_logp(
    scores: Any,
    row_index: int,
    generated_ids: Tensor,
    pad_token_id: int,
    eos_token_id: int | None,
) -> float:
    """Sum per-token log-probs over a generated sequence, stopping at the first eos/pad."""
    if scores is None:
        return 0.0
    import torch

    total = 0.0
    for token_index, raw_token_id in enumerate(generated_ids.tolist()):
        if token_index >= len(scores):
            break
        token_id = int(raw_token_id)
        if token_id == pad_token_id or (
            eos_token_id is not None and token_id == int(eos_token_id)
        ):
            break
        log_probs = torch.nn.functional.log_softmax(
            scores[token_index][row_index].float(), dim=-1
        )
        if token_id >= log_probs.shape[-1]:
            continue
        total += float(log_probs[token_id].item())
    return float(total)
