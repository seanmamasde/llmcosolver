"""Sync-free sorted-dispatch replacement for HF Gemma4TextExperts.forward."""

from __future__ import annotations

import torch

_HAS_GROUPED_MM = hasattr(torch, "_grouped_mm")


def fast_experts_forward(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    _, hidden = hidden_states.shape
    top_k = top_k_index.shape[1]
    flat_expert = top_k_index.reshape(-1)
    order = torch.argsort(flat_expert, stable=True)
    token_ids = order // top_k
    gathered = hidden_states.index_select(0, token_ids)
    counts = torch.bincount(flat_expert, minlength=self.num_experts)
    offs = counts.cumsum(0).to(torch.int32)
    if _HAS_GROUPED_MM and hidden_states.is_cuda:
        gate_up = torch._grouped_mm(
            gathered, self.gate_up_proj.transpose(1, 2), offs=offs
        )
        gate, up = gate_up.chunk(2, dim=-1)
        inter = self.act_fn(gate) * up
        out = torch._grouped_mm(inter, self.down_proj.transpose(1, 2), offs=offs)
    else:
        bounds = offs.cpu().tolist()
        pieces = []
        start = 0
        for expert_idx, end in enumerate(bounds):
            if end > start:
                seg = gathered[start:end]
                gate, up = torch.nn.functional.linear(
                    seg, self.gate_up_proj[expert_idx]
                ).chunk(2, dim=-1)
                pieces.append(
                    torch.nn.functional.linear(
                        self.act_fn(gate) * up, self.down_proj[expert_idx]
                    )
                )
            start = end
        out = torch.cat(pieces, dim=0) if pieces else gathered.new_zeros(0, hidden)
    weights = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
    weighted = (out.to(torch.float32) * weights).to(hidden_states.dtype)
    return torch.zeros_like(hidden_states).index_add(0, token_ids, weighted)


def patch_gemma4_experts() -> bool:
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
    except ImportError:
        return False
    if getattr(Gemma4TextExperts, "_tg_fast_patched", False):
        return True
    Gemma4TextExperts._original_forward = Gemma4TextExperts.forward
    Gemma4TextExperts.forward = fast_experts_forward
    Gemma4TextExperts._tg_fast_patched = True
    return True
