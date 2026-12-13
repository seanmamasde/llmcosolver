import json
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from extremal import make_env
from llmcosolver.backends import TransformersPolicy


def test_model_end_of_turn_ids_are_preserved_and_trimmed():
    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            return [1]

        def decode(self, tokens, **kwargs):
            return (
                '{"action":"ADD","id":0}' if tokens == [2] else "unwanted continuation"
            )

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.generation_config = SimpleNamespace(
                eos_token_id=[1, 106, 50], stop_strings=None
            )

        def generate(self, **kwargs):
            self.config_seen = kwargs["generation_config"]
            return SimpleNamespace(sequences=torch.tensor([[1, 2, 106, 3]]), scores=[])

        def compute_transition_scores(self, *args, **kwargs):
            return torch.tensor([[-0.7, -0.1, -0.8]])

    model = Model()
    env = make_env(n=3)
    env.reset()
    from llmcosolver.search_trace import SearchTrace
    policy = TransformersPolicy(model, Tokenizer())
    policy.trace = SearchTrace()
    proposal = policy.propose(env, 1, 17)[0]
    prompt, generation = policy.trace.events[1:]
    assert prompt["messages"] == env.messages() and prompt["prompt_ids"] == [1]
    assert generation["response"]["outputs"][0]["tokens"] == [2, 106, 3]
    assert generation["response"]["outputs"][0]["logprobs"] == pytest.approx([-.7, -.1, -.8])
    assert set(model.config_seen.eos_token_id) == {1, 106, 50}
    assert (
        proposal.action == 0
        and proposal.token_ids == (2,)
        and len(proposal.old_logprobs) == 1
    )


def test_colocated_vllm_lifecycle_exports_then_wakes_and_parks():
    from llmcosolver.backends import VllmPolicy

    calls = []
    engine = SimpleNamespace(
        sleep=lambda **kw: calls.append("sleep"), wake_up=lambda: calls.append("wake")
    )
    policy = VllmPolicy(
        engine, None, sync=lambda model: calls.append("export"), manage_sleep=True
    )
    policy.begin_rollout(None)
    policy.end_rollout()
    assert calls == ["sleep", "export", "wake", "sleep"]


def test_actual_transformers_sampling_logprobs_match_frozen_forward():
    from transformers import GPT2Config, GPT2LMHeadModel
    from llmcosolver.learning import Example, action_logprobs

    config = GPT2Config(
        vocab_size=32,
        n_embd=16,
        n_layer=1,
        n_head=2,
        n_positions=32,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        eos_token_id=31,
        pad_token_id=0,
        bos_token_id=1,
    )
    model = GPT2LMHeadModel(config)

    class Tokenizer:
        eos_token_id = 31
        pad_token_id = 0

        def apply_chat_template(self, *a, **kw):
            return [1, 2]

        def decode(self, tokens, **kw):
            return "invalid-" + ",".join(map(str, tokens))

    env = make_env(n=3)
    env.reset()
    proposals = TransformersPolicy(
        model, Tokenizer(), context=32, new_tokens=3
    ).propose(env, 2, 17)
    for p in proposals:
        if not p.token_ids:
            continue
        example = Example(p.prompt_ids, p.token_ids, p.old_logprobs, advantage=1.0)
        actual = action_logprobs(model, [example])
        assert torch.allclose(actual, torch.tensor(p.old_logprobs), atol=5e-6)
