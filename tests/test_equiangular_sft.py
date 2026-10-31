import random
from types import SimpleNamespace

import pytest
from extremal.constructions import equiangular

from llmcosolver.equiangular_sft import action_row, environment, generate_split, split_records
from llmcosolver.supervised_sft import encode_row, validate_rows


def witness(d=2):
    _, solution = equiangular(d)
    return dict(problem="equiangular_lines", parameters={"dimension": d}, solution=solution,
                objective=len(solution["seidel"]), geometry_class=f"fixture-{d}", global_status="globally_optimal")


def test_sft_examples_replay_exactly_and_stop_requires_an_attained_bound():
    for kind in ("ADD", "REMOVE", "STOP"):
        for seed in range(5):
            row = action_row(witness(), kind, random.Random(seed))
            validate_rows([row], environment)
            env = environment(row)
            assert "G = I + alpha*S" in env.messages()[0]["content"]
            assert "rank at most dimension" in env.messages()[0]["content"]
            assert not env.step(env.parse_action(row["action"]))[-1]["invalid_action"]
    smaller = {**witness(), "parameters": {"dimension": 4}, "solution": {
        "seidel": [[0, -1, -1], [-1, 0, -1], [-1, -1, 0]], "alpha": "1/3"}}
    with pytest.raises(ValueError, match="upper bound"):
        action_row(smaller, "STOP", random.Random(0))


def test_generation_has_all_action_kinds_and_unique_examples():
    rows = generate_split([witness()], 60, 51)
    assert len(rows) == len({row["example_id"] for row in rows}) == 60
    assert {row["kind"] for row in rows} == {"ADD", "REMOVE", "STOP"}
    assert all(row["on_policy"] is False for row in rows)
    validate_rows(rows, environment)


def test_geometry_split_keeps_embeddings_together_and_excludes_ood_duplicates():
    records = [{"parameters": {"dimension": d}, "solution": {"alpha": "1/5"},
                "geometry_class": f"class-{i}"} for d in (12, 13) for i in range(30)]
    records += [{"parameters": {"dimension": 15}, "solution": {"alpha": "1/5"},
                 "geometry_class": key} for key in ("class-0", "novel-ood")]
    parts = split_records(records, [2, 14], [15, 18], 17)
    ids = {split: {r["geometry_class"] for r in rows} for split, rows in parts.items()}
    assert ids["train"].isdisjoint(ids["validation"])
    assert ids["ood"] == {"novel-ood"}
    assert len(parts["validation"]) == 2*len(ids["validation"])


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(r["content"] for r in messages)+"\nAssistant:"

    def encode(self, text, **kwargs):
        return list(map(ord, text))


def test_sft_supervises_only_action_plus_one_eos_and_rejects_overflow():
    row = action_row(witness(), "ADD", random.Random(1))
    item = encode_row(Tokenizer(), row, 10000, 256)
    assert item.token_ids == (*map(ord, row["messages"][-1]["content"]), 1)
    assert item.imitation_weight == 1 and item.old_logprobs == ()
    with pytest.raises(ValueError, match="budget"):
        encode_row(Tokenizer(), row, 10, 8)


def test_evaluation_history_keeps_prompts_targets_and_raw_generations(tmp_path):
    import json
    torch = pytest.importorskip("torch")
    from test_learning import TinyLM
    from llmcosolver.supervised_sft import evaluate
    from llmcosolver.equiangular_sft import environment

    row = action_row(witness(), "ADD", random.Random(1))
    class LocalTokenizer(Tokenizer):
        def decode(self, tokens, **kwargs):
            return row["messages"][-1]["content"]

    model = TinyLM(vocab=128)
    model.generate = lambda **kwargs: torch.cat((kwargs["input_ids"], torch.tensor([[7, 1]])), dim=1)
    cfg = dict(context=10000, new_tokens=256, probe={"retain_traces": True})
    evaluate(model, LocalTokenizer(), {"validation": [row]}, environment, cfg, 3, tmp_path, 0, 1)
    history = json.loads(next((tmp_path / "validation/history").glob("*.json")).read_text())
    likelihood, generation = history["records"]
    assert likelihood["row"] == row
    assert len(likelihood["target_token_ids"]) == len(likelihood["logprobs"])
    assert generation["response_token_ids"] == [7, 1] and generation["row"] == row


def test_expert_only_train_mode_updates_without_ppo_and_remains_fp32():
    torch = pytest.importorskip("torch")
    from llmcosolver.learning import LossConfig, update, Example
    from llmcosolver.training import Trainer, TrainConfig

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 8)
            self.head = torch.nn.Linear(8, 128)
            self.modes = []

        def forward(self, input_ids, attention_mask=None):
            self.modes.append(self.training)
            return SimpleNamespace(logits=self.head(self.embed(input_ids)))

    model = Tiny()
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trainer = Trainer(model, optimizer, None, tokenizer=Tokenizer(), loss_config=LossConfig(kl=0, microbatch=1),
                      train_config=TrainConfig(rl_updates=0, expert_updates=1, expert_train_mode=True))
    item = encode_row(Tokenizer(), action_row(witness(), "REMOVE", random.Random(2)), 10000, 256)
    result = trainer.step([], experts=[item])
    assert model.modes == [True]
    assert result["search"] == [] and result["updates"][0]["policy_tokens"] == 0
    assert result["updates"][0]["imitation_tokens"] == len(item.token_ids)
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), before))
    assert all(p.dtype == torch.float32 for p in model.parameters())
    with pytest.raises(ValueError, match="supervised-only"):
        update(model, optimizer, [Example((1, 2), (3,), (-1.0,), 1)], LossConfig(kl=0), train_mode=True)


def _sync_worker(rank, directory):
    from datetime import timedelta
    from pathlib import Path
    import torch
    import torch.distributed as dist
    from llmcosolver.training import Trainer, TrainConfig

    directory = Path(directory)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method="file://"+str(directory / "rendezvous"), timeout=timedelta(seconds=30))
    try:
        model = torch.nn.Linear(2, 2)
        names = [("global_inv_freq", 3), ("sliding_inv_freq", 2)]
        for name, length in names if rank == 0 else reversed(names):
            model.register_buffer(name, torch.full((length,), float(rank+1)))
        optimizer = torch.optim.AdamW(model.parameters())
        Trainer(model, optimizer, None, train_config=TrainConfig(rl_updates=0))
        assert torch.equal(model.global_inv_freq, torch.ones(3))
        assert torch.equal(model.sliding_inv_freq, torch.ones(2))
        (directory / f"rank{rank}.ok").write_text("synchronized")
    finally:
        dist.destroy_process_group()


def test_distributed_sync_handles_different_buffer_registration_orders(tmp_path):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(_sync_worker, args=(str(tmp_path),), nprocs=2, join=True)
    assert (tmp_path / "rank0.ok").exists() and (tmp_path / "rank1.ok").exists()
