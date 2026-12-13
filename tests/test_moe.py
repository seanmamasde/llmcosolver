from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
from llmcosolver.moe import fast_experts_forward


def test_sorted_dispatch_matches_independent_expert_sum_and_gradients():
    torch.manual_seed(3)
    experts = SimpleNamespace(
        num_experts=3,
        gate_up_proj=torch.randn(3, 8, 4),
        down_proj=torch.randn(3, 4, 4),
        act_fn=torch.nn.functional.silu,
    )
    x = torch.randn(7, 4, requires_grad=True)
    indices = torch.tensor([[0, 2], [1, 0], [2, 1], [1, 2], [0, 1], [2, 0], [1, 0]])
    weights = torch.rand(7, 2)
    weights /= weights.sum(-1, keepdim=True)
    actual = fast_experts_forward(experts, x, indices, weights)
    rows = []
    for i in range(len(x)):
        outputs = []
        for j in range(2):
            e = indices[i, j]
            gate, up = torch.nn.functional.linear(x[i], experts.gate_up_proj[e]).chunk(
                2
            )
            outputs.append(
                torch.nn.functional.linear(
                    experts.act_fn(gate) * up, experts.down_proj[e]
                )
                * weights[i, j]
            )
        rows.append(sum(outputs))
    expected = torch.stack(rows)
    assert torch.allclose(actual, expected, atol=1e-6)
    ga = torch.autograd.grad(actual.sum(), x, retain_graph=True)[0]
    gb = torch.autograd.grad(expected.sum(), x)[0]
    assert torch.allclose(ga, gb, atol=1e-6)


def test_bfloat16_dispatch_reduces_each_tokens_routes_in_order():
    # The three terms cancel in exact arithmetic except for the middle contribution.
    experts = SimpleNamespace(
        num_experts=3,
        gate_up_proj=torch.ones(3, 2, 1, dtype=torch.bfloat16),
        down_proj=torch.tensor([512, 1, -512], dtype=torch.bfloat16).reshape(3, 1, 1),
        act_fn=lambda x: x,
    )
    x = torch.ones(2, 1, dtype=torch.bfloat16)
    indices = torch.tensor([[2, 1, 0], [0, 2, 1]])
    weights = torch.tensor([[0.25, 0.5, 0.25], [0.375, 0.375, 0.25]])
    y = fast_experts_forward(experts, x, indices, weights)
    assert y.dtype == x.dtype and y.tolist() == [[0.5], [0.25]]
