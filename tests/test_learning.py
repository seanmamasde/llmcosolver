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


def test_search_semantics_migration_is_explicit_and_preserves_adam(tmp_path):
    from llmcosolver.search import LEGACY_SEARCH_SEMANTICS, SEARCH_SEMANTICS

    model = TinyLM()
    optimizer = torch.optim.Adam(model.parameters())
    trainer = Trainer(model, optimizer, None, loss_config=LossConfig(kl=0))
    update(model, optimizer, [Example((1,), (2,), imitation_weight=1)], LossConfig(kl=0))
    trainer.round = 108
    trainer.evaluation_state = {"manifest_sha256": "same-roots", "max_seconds": 1500}
    path = tmp_path / "legacy.pt"
    trainer.save(path)
    state = torch.load(path, weights_only=True)
    state.pop("search_semantics")
    torch.save(state, path)
    with pytest.raises(ValueError, match="explicit migration"):
        trainer.load(path)
    trainer.load(path, migrate_search_from=LEGACY_SEARCH_SEMANTICS)
    assert trainer.round == 108
    assert all(torch.equal(p, state["trainable_state"][name]) for name, p in model.named_parameters())
    assert all(torch.equal(value, optimizer.state_dict()["state"][key][name])
               for key, values in state["optimizer"]["state"].items() for name, value in values.items())
    assert trainer.evaluation_state["manifest_sha256"] == "same-roots"
    assert trainer.evaluation_state["search_semantics"] == SEARCH_SEMANTICS
    assert trainer.search_migrations == [dict(from_semantics=LEGACY_SEARCH_SEMANTICS,
                                             to_semantics=SEARCH_SEMANTICS, at_round=108)]
    trainer.save(tmp_path / "migrated.pt")
    trainer.load(tmp_path / "migrated.pt")
    assert len(trainer.search_migrations) == 1


def test_empty_policy_batch_preserves_adam_then_expert_updates():
    model = TinyLM()
    optimizer = torch.optim.AdamW(model.parameters())
    expert = Example((1,), (2,), imitation_weight=1)
    update(model, optimizer, [expert], LossConfig(kl=0))
    weights, adam = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
    assert update(model, optimizer, [], LossConfig(kl=0))["optimizer_steps"] == 0
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in weights.items())
    assert all(torch.equal(value, optimizer.state_dict()["state"][key][name])
               for key, values in adam["state"].items() for name, value in values.items())
    assert update(model, optimizer, [expert], LossConfig(kl=0))["optimizer_steps"] == 1
    assert all(int(s["step"]) == 2 for s in optimizer.state.values())


def test_loss_trace_preserves_update_and_exact_example_mapping():
    torch.manual_seed(7)
    a,b = TinyLM(),TinyLM()
    b.load_state_dict(a.state_dict())
    data = samples(a)
    events=[]
    config=LossConfig(kl=0,microbatch=1)
    update(a,torch.optim.AdamW(a.parameters()),data,config)
    result=update(b,torch.optim.AdamW(b.parameters()),data,config,
                  trace=lambda event,**value:events.append({"event":event,**value}))
    assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
    assert [e["examples"][0] for e in events if e["event"]=="loss_batch"] == data
    assert events[-1]["preclip_norm"] == result["gradient_norm"]
    assert events[-1]["parameter_change_norm"] > 0
    assert events[-1]["clipped_gradient_dot_change"] < 0
    assert any(e["event"]=="gradients" and e["parameters"] for e in events)


def test_informative_filter_runs_before_example_cap(monkeypatch):
    import llmcosolver.training as training
    from llmcosolver.training import TrainConfig

    items = [Example((1,), (2,), (0.0,), 0.0) for _ in range(100)]
    items += [Example((1,), (3,), (0.0,), 1.0), Example((1,), (4,), imitation_weight=1)]
    seen = []
    monkeypatch.setattr(training, "search", lambda *a, **kw: SimpleNamespace(summary=lambda: {}))
    monkeypatch.setattr(training, "examples_from_tree", lambda *a: items)
    monkeypatch.setattr(training, "update", lambda m, o, samples, *a, **kw: seen.extend(samples) or {})
    trainer = Trainer(TinyLM(), None, None,
        train_config=TrainConfig(rl_updates=1, expert_updates=0, max_policy_examples=2, informative_only=True))
    trainer.step([object()])
    assert len(seen) == 2 and all(x.advantage or x.imitation_weight for x in seen)
