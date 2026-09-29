"""Real two-process CPU check of ragged token normalization and unused gradients."""

from pathlib import Path
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
from llmcosolver.learning import Example, LossConfig, action_logprobs, update


class Conditional(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.used = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3, 0.4]))
        self.unused = torch.nn.Parameter(torch.tensor([0.4, 0.3, 0.2, 0.1]))

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.used.expand(*input_ids.shape, 4))


def setup():
    model = Conditional()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    (model.used.sum() + model.unused.sum()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    item = Example((1,), (2,), (0.0,), advantage=1.0)
    with torch.no_grad():
        old = tuple(action_logprobs(model, [item]).tolist())
    return model, opt, Example((1,), (2,), old, advantage=1.0)


def worker(rank, directory):
    directory = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method="file://" + str(directory / "rendezvous"),
        rank=rank,
        world_size=2,
    )
    model, opt, item = setup()
    before = model.unused.detach().clone()
    result = update(
        model, opt, [item] if rank == 0 else [], LossConfig(kl=0, max_grad_norm=100)
    )
    assert result["policy_tokens"] == 1 and torch.equal(before, model.unused)
    assert int(opt.state[model.unused]["step"]) == 1
    if rank == 0:
        torch.save(
            {"used": model.used.detach(), "unused": model.unused.detach()},
            directory / "result.pt",
        )
    dist.barrier()
    dist.destroy_process_group()


def test_distributed_matches_one_global_batch_with_empty_rank(tmp_path):
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo unavailable")
    mp.spawn(worker, args=(str(tmp_path),), nprocs=2, join=True)
    expected, opt, item = setup()
    update(expected, opt, [item], LossConfig(kl=0, max_grad_norm=100))
    actual = torch.load(tmp_path / "result.pt", weights_only=True)
    assert torch.allclose(actual["used"], expected.used, atol=1e-7)
    assert torch.equal(actual["unused"], expected.unused)
