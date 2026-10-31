"""Action-token PPO/GRPO and separate imitation, with global token normalization.

Optional torch.distributed uses manual gradient SUM, not DDP hooks/averaging.
This permits ragged local batches while preserving one global token objective.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Example:
    prompt_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    old_logprobs: tuple[float, ...] = ()
    advantage: float = 0.0
    imitation_weight: float = 0.0

    def __post_init__(self):
        if not self.prompt_ids or not self.token_ids:
            raise ValueError("nonempty prompt/action required")
        if self.imitation_weight < 0:
            raise ValueError("negative imitation weight")
        if not self.imitation_weight and len(self.old_logprobs) != len(self.token_ids):
            raise ValueError("PPO examples require aligned behavior logprobs")
        if not math.isfinite(self.advantage) or any(
            not math.isfinite(x) for x in self.old_logprobs
        ):
            raise ValueError("nonfinite training example")


@dataclass(frozen=True)
class LossConfig:
    clip_low: float = 0.2
    clip_high: float = 0.3
    kl: float = 0.02
    imitation: float = 0.1
    max_grad_norm: float = 1.0
    microbatch: int = 4

    def __post_init__(self):
        if (
            self.microbatch < 1
            or self.max_grad_norm <= 0
            or min(self.clip_low, self.clip_high, self.kl, self.imitation) < 0
        ):
            raise ValueError("invalid loss configuration")
        if not all(
            math.isfinite(x)
            for x in (
                self.clip_low,
                self.clip_high,
                self.kl,
                self.imitation,
                self.max_grad_norm,
            )
        ):
            raise ValueError("nonfinite loss configuration")


def encode_teacher(tokenizer, messages, text, weight=1.0):
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt = tuple(tokenizer.encode(prefix, add_special_tokens=False))
    full = tuple(tokenizer.encode(prefix + text, add_special_tokens=False))
    if full[: len(prompt)] != prompt:
        raise ValueError("prompt/action token boundary is not prefix-stable")
    return Example(prompt, full[len(prompt) :], imitation_weight=weight)


def examples_from_tree(result, tokenizer=None):
    examples = []
    for node in result.nodes:
        sample = node.proposal
        if sample is None:
            continue
        if sample.origin == "policy" and node.advantage_ready and sample.token_ids and sample.old_logprobs:
            examples.append(
                Example(
                    sample.prompt_ids,
                    sample.token_ids,
                    sample.old_logprobs,
                    node.advantage,
                )
            )
        elif (
            sample.origin == "synthetic"
            and node.imitation_weight > 0
            and tokenizer is not None
        ):
            examples.append(
                encode_teacher(
                    tokenizer,
                    node.parent.env.messages(),
                    sample.text,
                    node.imitation_weight,
                )
            )
    return examples


def action_logprobs(model, batch, pad_id=0):
    import torch

    device = next(model.parameters()).device
    lengths = [len(x.prompt_ids) + len(x.token_ids) for x in batch]
    ids = torch.full(
        (len(batch), max(lengths)), pad_id, dtype=torch.long, device=device
    )
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, x in enumerate(batch):
        ids[i, : lengths[i]] = torch.tensor(x.prompt_ids + x.token_ids, device=device)
        attention[i, : lengths[i]] = 1
        mask[i, len(x.prompt_ids) : lengths[i]] = True
    dtype = getattr(model, "dtype", None)
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and dtype == torch.bfloat16,
    ):
        logits = model(input_ids=ids, attention_mask=attention).logits
    rows, cols = mask[:, 1:].nonzero(as_tuple=True)
    values = logits[:, :-1, :][rows, cols].float().log_softmax(-1)
    return values.gather(-1, ids[:, 1:][rows, cols, None]).squeeze(-1)


def _distributed():
    import torch.distributed as dist

    return dist if dist.is_available() and dist.is_initialized() else None


def update(
    model, optimizer, examples, config=LossConfig(), *, reference_model=None, pad_id=0, train_mode=False,
    trace=None
):
    import torch

    params = [p for _, p in sorted(model.named_parameters()) if p.requires_grad]
    if not params or any(p.dtype != torch.float32 for p in params):
        raise ValueError(
            "trainable parameters/Adam moments must be FP32; freeze base weights and cast adapters"
        )
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        raise ValueError(
            "manual global gradient normalization expects an unwrapped model, not DDP"
        )
    device = params[0].device
    dist = _distributed()
    counts = torch.tensor(
        [
            sum(len(x.token_ids) for x in examples if not x.imitation_weight),
            sum(len(x.token_ids) for x in examples if x.imitation_weight),
        ],
        device=device,
        dtype=torch.float64,
    )
    if dist:
        dist.all_reduce(counts)
    if not counts.sum():
        return {"optimizer_steps": 0, "policy_tokens": 0, "imitation_tokens": 0}
    if train_mode and counts[0]:
        raise ValueError("train-mode updates are supervised-only; PPO needs deterministic eval mode")
    if config.kl and counts[0]:
        if reference_model is model:
            raise ValueError("reference must be separate and frozen")
        if reference_model is not None and any(
            p.requires_grad for p in reference_model.parameters()
        ):
            raise ValueError("freeze reference_model parameters")
        if reference_model is None and not callable(
            getattr(model, "disable_adapter", None)
        ):
            raise ValueError("KL requires a frozen reference or PEFT disable_adapter")
    model.train() if train_mode else model.eval()  # SFT can use activation checkpointing.
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(6, device=device, dtype=torch.float64)
    for start in range(0, len(examples), config.microbatch):
        batch = examples[start : start + config.microbatch]
        new = action_logprobs(model, batch, pad_id)
        old = torch.tensor(
            [
                v
                for x in batch
                for v in (
                    x.old_logprobs
                    if not x.imitation_weight
                    else (0.0,) * len(x.token_ids)
                )
            ],
            device=device,
        )
        advantages = torch.tensor(
            [x.advantage for x in batch for _ in x.token_ids], device=device
        )
        weights = torch.tensor(
            [x.imitation_weight for x in batch for _ in x.token_ids], device=device
        )
        policy_mask = weights == 0
        il_mask = ~policy_mask
        ratio = (new - old).exp()
        surrogate = torch.minimum(
            ratio * advantages,
            ratio.clamp(1 - config.clip_low, 1 + config.clip_high) * advantages,
        )
        pg = -surrogate[policy_mask].sum() / counts[0].clamp_min(1)
        il = -(new[il_mask] * weights[il_mask]).sum() / counts[1].clamp_min(1)
        kl = new.sum() * 0
        reference = None
        if config.kl and policy_mask.any():
            if reference_model is not None:
                reference_model.eval()
                with torch.no_grad():
                    reference = action_logprobs(reference_model, batch, pad_id)
            else:
                disable = getattr(model, "disable_adapter", None)
                if disable is None:
                    raise ValueError(
                        "KL requires a frozen reference model or PEFT disable_adapter"
                    )
                with torch.no_grad(), disable():
                    reference = action_logprobs(model, batch, pad_id)
            delta = reference.to(new.device) - new
            kl = (delta.exp() - delta - 1)[policy_mask].sum() / counts[0].clamp_min(1)
        loss = pg + config.kl * kl + config.imitation * il
        if trace is not None:
            trace("loss_batch", start=start, examples=batch, new_logprobs=new.detach().cpu().tolist(),
                  reference_logprobs=reference.detach().cpu().tolist() if reference is not None else None,
                  ratio=ratio.detach().cpu().tolist(), advantages=advantages.cpu().tolist(),
                  imitation_weights=weights.cpu().tolist(),
                  global_policy_tokens=int(counts[0]), global_imitation_tokens=int(counts[1]),
                  policy_loss=float(pg.detach()), imitation_loss=float(il.detach()), kl=float(kl.detach()))
        loss.backward()
        with torch.no_grad():
            denominator = counts[0].clamp_min(1)
            log_ratio = (new-old)[policy_mask]
            approximate_kl = (log_ratio.exp()-log_ratio-1).sum()/denominator
            clipped = ((ratio[policy_mask] < 1-config.clip_low) |
                       (ratio[policy_mask] > 1+config.clip_high)).sum()/denominator
            ratio_mean = ratio[policy_mask].sum()/denominator
            totals += torch.stack((pg.detach(), il.detach(), kl.detach(), approximate_kl,
                                   clipped, ratio_mean)).double()
    if dist:
        present = torch.tensor(
            [p.grad is not None for p in params], device=device, dtype=torch.int32
        )
        dist.all_reduce(present)
        for p, used in zip(params, present.tolist(), strict=True):
            if used:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            else:
                p.grad = (
                    None  # Adam momentum/decay must skip globally unused parameters.
                )
        dist.all_reduce(totals)
    if trace is not None:
        trace("gradients", parameters=[dict(name=name, norm=float(p.grad.float().norm()),
              max_abs=float(p.grad.abs().max())) for name,p in model.named_parameters() if p.grad is not None])
    norm = torch.nn.utils.clip_grad_norm_(
        params, config.max_grad_norm, error_if_nonfinite=True
    )
    before_step = [p.detach().clone() for p in params] if trace is not None else None
    optimizer.step()
    if trace is not None:
        with torch.no_grad():
            changes = [p-old for p,old in zip(params,before_step,strict=True)]
            change_norm = torch.stack([delta.square().sum() for delta in changes]).sum().sqrt()
            gradient_dot_change = torch.stack([(p.grad*delta).sum() for p,delta in zip(params,changes,strict=True)
                                              if p.grad is not None]).sum()
        trace("optimizer_step", preclip_norm=float(norm), max_grad_norm=config.max_grad_norm,
              parameter_change_norm=float(change_norm), clipped_gradient_dot_change=float(gradient_dot_change),
              adam_steps=sorted({int(s["step"]) for s in optimizer.state.values() if "step" in s}))
    return {
        "optimizer_steps": 1,
        "policy_tokens": int(counts[0]),
        "imitation_tokens": int(counts[1]),
        "policy_loss": float(totals[0]),
        "imitation_loss": float(totals[1]),
        "kl": float(totals[2]),
        "gradient_norm": float(norm),
        "behavior_approx_kl": float(totals[3]),
        "clip_fraction": float(totals[4]),
        "ratio_mean": float(totals[5]),
    }
