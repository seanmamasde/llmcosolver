import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("accelerate")
pytest.importorskip("pyarrow")

from llmcosolver.ssset.config import DistConfig
from llmcosolver.ssset.train.checkpointing import (
    CheckpointContext,
    load_resume_state,
    save_resume_state,
)
from llmcosolver.ssset.train.policy.loss import build_action_token_mask, grpo_loss
from llmcosolver.ssset.train.rules_sft import sft_tensors


class TinyTokenizer:
    eos_token_id = ord("~")

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        text = "".join(
            f"{m['role']}:\n{m['content']}"
            + ("~" if m["role"] == "assistant" else "")
            + "\n"
            for m in messages
        )
        return text + ("assistant:\n" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def save_pretrained(self, path):
        (path / "tokenizer_config.json").write_text("{}")


def tiny_model():
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(13)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
            vocab_size=128,
            max_position_embeddings=64,
        )
    )
    return get_peft_model(
        model,
        LoraConfig(
            r=2,
            lora_alpha=2,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )


def context(model):
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-6
    )
    accelerator = SimpleNamespace(
        unwrap_model=lambda m: m,
        wait_for_everyone=lambda: None,
        is_main_process=True,
        num_processes=1,
    )
    return CheckpointContext(
        accelerator=accelerator,
        model=model,
        optimizer=optimizer,
        tokenizer=TinyTokenizer(),
        dist_cfg=DistConfig(),
    )


def test_sft_includes_one_eos_but_rl_scores_only_action():
    tok = TinyTokenizer()
    action = '{"action":"REMOVE","id":2}'
    messages = [
        {"role": "user", "content": "choose"},
        {"role": "assistant", "content": action},
    ]
    ids, rl = build_action_token_mask(tok, messages[:-1], action)
    sft_ids, sft = sft_tensors(tok, messages)
    assert torch.equal(ids, sft_ids)
    assert tok.decode(ids[rl.bool()].tolist()) == action
    assert tok.decode(ids[sft.bool()].tolist()) == action + "~"
    assert int(sft.sum() - rl.sum()) == 1


def test_asymmetric_clipping_and_masked_gradients():
    new = torch.log(torch.tensor([1.5, 0.5, 1.25, 1.8])).requires_grad_()
    loss, metrics = grpo_loss(
        new,
        torch.zeros(4),
        torch.zeros(4),
        torch.tensor([1.0, -1.0, 1.0, 100.0]),
        torch.tensor([1.0, 1.0, 1.0, 0.0]),
        clip_ratio=0.2,
        clip_ratio_high=0.3,
        kl_coef=0,
    )
    assert loss.item() == pytest.approx(-(1.3 - 0.8 + 1.25) / 3)
    loss.backward()
    assert new.grad[3] == 0 and torch.isfinite(new.grad).all()
    assert metrics["policy_clip_fraction"] == pytest.approx(2 / 3)


def test_checkpoint_restores_adapter_adam_and_step_from_external_directory(tmp_path):
    from peft import get_peft_model_state_dict

    original = context(tiny_model())
    ids = torch.tensor([[1, 2, 4, 5, 7]])
    for _ in range(3):
        original.model(input_ids=ids, labels=ids).loss.backward()
        original.optimizer.step()
        original.optimizer.zero_grad(set_to_none=True)
    saved = save_resume_state(original, tmp_path / "source", 910)
    fresh = context(tiny_model())
    assert load_resume_state(fresh, saved) == 910
    before, after = (
        get_peft_model_state_dict(original.model),
        get_peft_model_state_dict(fresh.model),
    )
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)
    a, b = original.optimizer.state_dict(), fresh.optimizer.state_dict()
    assert a["param_groups"] == b["param_groups"]
    for key in a["state"]:
        for field in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(a["state"][key][field], b["state"][key][field])
    assert all(
        p.dtype == torch.float32 for p in fresh.model.parameters() if p.requires_grad
    )
    assert (
        json.loads((saved / "train_step.json").read_text())["search_protocol"]
        == "budget-best-v1"
    )
