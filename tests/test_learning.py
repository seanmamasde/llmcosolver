import copy
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from extremal import make_env
from llmcosolver import Proposal, SearchConfig
from llmcosolver.learning import Example, LossConfig, action_logprobs, update
from llmcosolver.training import Trainer


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=32):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab, 8)
        self.output = torch.nn.Linear(8, vocab)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.output(self.embedding(input_ids)))


def samples(model):
    shapes = [((1, 2), (3, 4), 1.0), ((2,), (5,), -1.0)]
    result = []
    for prompt, tokens, adv in shapes:
        dummy = Example(prompt, tokens, tuple(0.0 for _ in tokens), adv)
        with torch.no_grad():
            old = tuple(action_logprobs(model, [dummy]).tolist())
        result.append(Example(prompt, tokens, old, adv))
    result.append(Example((3,), (6, 7, 8), imitation_weight=1.0))
    return result


def test_global_token_normalization_is_invariant_to_microbatch_partition():
    torch.manual_seed(17)
    a = TinyLM()
    b = copy.deepcopy(a)
    data = samples(a)
    ra = update(
        a,
        torch.optim.SGD(a.parameters(), lr=0.01),
        data,
        LossConfig(kl=0, imitation=1, microbatch=1, max_grad_norm=100),
    )
    rb = update(
        b,
        torch.optim.SGD(b.parameters(), lr=0.01),
        data,
        LossConfig(kl=0, imitation=1, microbatch=3, max_grad_norm=100),
    )
    assert (
        ra["policy_tokens"] == rb["policy_tokens"] == 3 and ra["imitation_tokens"] == 3
    )
    assert all(
        torch.allclose(x, y, atol=1e-7) for x, y in zip(a.parameters(), b.parameters())
    )


def test_action_logprobs_only_count_response_tokens():
    torch.manual_seed(3)
    model = TinyLM()
    ex = Example((1, 2, 3), (4, 5), (0.0, 0.0))
    actual = action_logprobs(model, [ex])
    logits = model(torch.tensor([[1, 2, 3, 4, 5]])).logits.log_softmax(-1)
    expected = torch.stack([logits[0, 2, 4], logits[0, 3, 5]])
    assert torch.allclose(actual, expected) and actual.shape == (2,)


def test_fp32_and_reference_contracts():
    model = TinyLM()
    data = samples(model)
    with pytest.raises(ValueError, match="separate and frozen"):
        update(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            data,
            reference_model=model,
        )
    model.bfloat16()
    with pytest.raises(ValueError, match="FP32"):
        update(
            model, torch.optim.SGD(model.parameters(), lr=0.1), data, LossConfig(kl=0)
        )


class ToyPolicy:
    """A real sampled categorical policy, with one token encoding each action."""

    def __init__(self, model):
        self.model = model

    def propose(self, env, count, seed):
        with torch.no_grad():
            logp = self.model(torch.tensor([[1]])).logits[0, 0].log_softmax(-1)
        tokens = torch.multinomial(
            logp.exp(),
            count,
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        ).tolist()
        result = []
        for token in tokens:
            action = token - 1 if 1 <= token <= env.action_space.n else None
            text = (
                json.dumps(env.action_dict(action), separators=(",", ":"))
                if action is not None
                else "invalid"
            )
            result.append(
                Proposal(action, text, "policy", (1,), (token,), (float(logp[token]),))
            )
        return result


def test_two_rl_one_il_and_exact_optimizer_resume(tmp_path):
    torch.manual_seed(17)
    model = TinyLM()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    trainer = Trainer(
        model,
        opt,
        ToyPolicy(model),
        search_config=SearchConfig(
            horizon=4, lookahead=2, children=3, expansions=6, force_kinds=()
        ),
        loss_config=LossConfig(kl=0),
    )
    env = make_env(n=5, horizon=4)
    env.reset()
    result = trainer.step([env], experts=[Example((1,), (2,), imitation_weight=1.0)])
    assert [x["optimizer_steps"] for x in result["updates"]] == [1, 1, 1]
    assert {int(s["step"]) for s in opt.state.values()} == {3}
    path = tmp_path / "resume.pt"
    trainer.save(path)
    expected = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1)
    trainer.load(path)
    assert trainer.round == 1 and all(
        torch.equal(model.state_dict()[k], v) for k, v in expected.items()
    )


def test_resume_rejects_changed_adapter_scaling(tmp_path):
    model = TinyLM()
    model.peft_config = {
        "default": SimpleNamespace(to_dict=lambda: {"r": 32, "lora_alpha": 64})
    }
    trainer = Trainer(
        model,
        torch.optim.Adam(model.parameters()),
        ToyPolicy(model),
        loss_config=LossConfig(kl=0),
    )
    path = tmp_path / "adapter.pt"
    trainer.save(path)
    model.peft_config = {
        "default": SimpleNamespace(to_dict=lambda: {"r": 32, "lora_alpha": 32})
    }
    with pytest.raises(ValueError, match="adapter configuration"):
        trainer.load(path)
