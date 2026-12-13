"""Gemma4 sorted expert dispatch."""


def fast_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    import torch

    _, hidden = hidden_states.shape
    top_k = top_k_index.shape[1]
    flat = top_k_index.reshape(-1)
    order = torch.argsort(flat, stable=True)
    token_ids = order // top_k
    gathered = hidden_states.index_select(0, token_ids)
    offsets = torch.bincount(flat, minlength=self.num_experts).cumsum(0).to(torch.int32)
    if hasattr(torch, "_grouped_mm") and hidden_states.is_cuda:
        gate, up = torch._grouped_mm(
            gathered, self.gate_up_proj.transpose(1, 2), offs=offsets
        ).chunk(2, dim=-1)
        result = torch._grouped_mm(
            self.act_fn(gate) * up, self.down_proj.transpose(1, 2), offs=offsets
        )
    else:
        pieces = []
        start = 0
        for expert, end in enumerate(offsets.cpu().tolist()):
            if end > start:
                gate, up = torch.nn.functional.linear(
                    gathered[start:end], self.gate_up_proj[expert]
                ).chunk(2, dim=-1)
                pieces.append(
                    torch.nn.functional.linear(
                        self.act_fn(gate) * up, self.down_proj[expert]
                    )
                )
            start = end
        result = torch.cat(pieces, dim=0) if pieces else gathered.new_zeros(0, hidden)
    weights = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
    weighted = (result.float() * weights).to(hidden_states.dtype)
    # Restore router order before reducing. Concurrent CUDA additions can change the next token.
    routed = weighted.index_select(0, torch.argsort(order))
    return routed.reshape(hidden_states.shape[0], top_k, hidden).sum(dim=1)


def patch_gemma4_experts():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

    if not getattr(Gemma4TextExperts, "_llmcosolver_patched", False):
        Gemma4TextExperts._llmcosolver_original_forward = Gemma4TextExperts.forward
        Gemma4TextExperts.forward = fast_experts_forward
        Gemma4TextExperts._llmcosolver_patched = True
