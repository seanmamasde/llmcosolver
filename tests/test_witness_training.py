import gzip
import json
from types import SimpleNamespace

import pytest

from extremal import load_witnesses
from llmcosolver import inspect_training
from llmcosolver.episodes import EpisodeConfig, WitnessSampler, build_episode
from llmcosolver.data import validate


CASES = [
    ("salem_spencer", {"n": 4}, [1, 2, 4], 3),
    ("kissing_number", {"dimension": 1}, {"gram": [[1, -1], [-1, 1]]}, 2),
    (
        "equiangular_lines",
        {"dimension": 2},
        {"seidel": [[0, -1, -1], [-1, 0, -1], [-1, -1, 0]], "alpha": "1/2"},
        3,
    ),
]


def dataset(tmp_path, case):
    name, parameters, solution, objective = case
    path = tmp_path / name
    path.mkdir()
    row = {
        "schema": "extremal.witness.v1",
        "record": "witness",
        "problem": name,
        "parameters": parameters,
        "solution": solution,
        "objective": objective,
        "global_status": "globally_optimal",
    }
    (path / "witnesses.jsonl").write_text(json.dumps(row) + "\n")
    return path, row


def config():
    return {
        "train_size_range": [1, 4],
        "eval_size_range": [5, 8],
        "episode": {"empty_probability": 1, "max_points": 16, "angle_grid": ["1/2"]},
        "search": {
            "horizon": 8,
            "lookahead": 3,
            "children": 2,
            "expansions": 3,
            "max_nodes": 32,
        },
        "loss": {"kl": 0, "microbatch": 1},
        "rollout": {"context": 8192, "new_tokens": 1024},
        "expert_actions_per_rank": 2,
    }


@pytest.mark.parametrize("case", CASES)
def test_public_data_to_teacher_replay_and_inspection(tmp_path, case):
    path, row = dataset(tmp_path, case)
    loaded = next(load_witnesses(case[0], path, verify=True))
    episode = build_episode(
        loaded,
        EpisodeConfig(horizon=8, empty_probability=1, angle_grid=("1/2",)),
        seed=5,
    )
    steps = list(episode.teacher_states())
    replay = episode.env.clone()
    for state, text in steps:
        assert state.key() == replay.key()
        assert not replay.step(replay.parse_action(text))[-1]["invalid_action"]
    assert replay.info()["objective"] == row["objective"]
    assert replay.best_solution() == episode.target
    assert validate(path)["records_verified"] == 1
    report = inspect_training(case[0], path, config())
    assert report["sampling"] == "uniform_size_then_witness"


def test_wrong_schema_and_angle_leakage_rejected(tmp_path):
    with pytest.raises(ValueError):
        validate(tmp_path)
    path, row = dataset(tmp_path, CASES[2])
    with pytest.raises(ValueError, match="angle_grid"):
        inspect_training(CASES[2][0], path, {**config(), "episode": {}})
    with pytest.raises(ValueError, match="angle"):
        build_episode(row, EpisodeConfig(angle_grid=("1/3",)))
    with pytest.raises(ValueError, match="strictly above"):
        inspect_training(CASES[2][0], path, {**config(), "eval_size_range": [4, 8]})


def test_sampling_balances_size_not_row_count(tmp_path):
    path, row = dataset(tmp_path, CASES[0])
    bigger = {**row, "parameters": {"n": 5}, "solution": [1, 2, 4, 5], "objective": 4}
    with (path / "witnesses.jsonl").open("a") as handle:
        for _ in range(1000):
            handle.write(json.dumps(bigger) + "\n")
    sampler = WitnessSampler("salem_spencer", path, [4, 5])
    fraction = (
        sum(sampler.sample(i)["parameters"]["n"] == 5 for i in range(4000)) / 4000
    )
    assert 0.46 < fraction < 0.54


def test_structured_policy_action_outside_baseline_menu_stays_on_policy():
    from extremal import make_env
    from llmcosolver import Proposal, SearchConfig, search

    env = make_env("kissing_number", mode="gram", dimension=3, horizon=4)
    env.reset(options={"solution": {"gram": [[1, 0], [0, 1]]}})
    text = '{"action":"ADD","row":["-3/5","-4/5"]}'
    action = env.parse_action(text)
    assert env.is_legal(action) and action not in env.candidate_actions()

    class Policy:
        def propose(self, env, count, seed):
            texts = ['{"action":"STOP"}', '{"action":"REMOVE","id":0}', text]
            return [Proposal(env.parse_action(t), t, "policy") for t in texts]

    result = search(env, Policy(), SearchConfig(horizon=4, expansions=1, children=2))
    child = next(c for c in result.root.children if c.proposal.action == action)
    assert child.proposal.origin == "policy" and not child.invalid


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, **kwargs
    ):
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in messages)
        text += "assistant:" if add_generation_prompt else ""
        return self.encode(text) if tokenize else text

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def test_prompt_ids_accept_current_mapping_return_shape():
    from llmcosolver.backends import prompt_ids

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: {
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]],
        }
    )
    env = SimpleNamespace(messages=lambda **kw: [])
    assert prompt_ids(tokenizer, env, context=16, new_tokens=2) == (1, 2, 3)


@pytest.mark.parametrize("case", CASES)
def test_same_training_entry_runs_two_rl_and_one_il(tmp_path, case):
    torch = pytest.importorskip("torch")
    from llmcosolver import train
    from llmcosolver.api import Proposal
    from llmcosolver.learning import action_logprobs, encode_teacher
    from llmcosolver.policies import action_candidates

    path, _ = dataset(tmp_path, case)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 8)
            self.head = torch.nn.Linear(8, 128)
            self.config = SimpleNamespace(_name_or_path="tiny")

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(logits=self.head(self.embed(input_ids)))

    model, tokenizer = Tiny(), Tokenizer()

    class Policy:
        def propose(self, env, count, seed):
            actions = action_candidates(env)
            samples = []
            for index in range(count):
                action = actions[index % len(actions)]
                text = json.dumps(env.action_dict(action), separators=(",", ":"))
                item = encode_teacher(tokenizer, env.messages(), text)
                with torch.no_grad():
                    old = tuple(action_logprobs(model, [item]).tolist())
                samples.append(
                    Proposal(
                        action, text, "policy", item.prompt_ids, item.token_ids, old
                    )
                )
            return samples

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6)
    initial_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    before = [p.detach().clone() for p in model.parameters()]
    result = train(
        case[0],
        path,
        config(),
        model=model,
        tokenizer=tokenizer,
        policy=Policy(),
        optimizer=optimizer,
        output=tmp_path / "run",
        rounds=1,
    )
    assert result["round"] == 1
    updates = result["metrics"]["updates"]
    assert len(updates) == 3 and updates[-1]["optimizer_steps"] == 1
    # A three-call search may leave siblings unknown; that PPO pass must be skipped.
    assert all(u["optimizer_steps"] == int(u["policy_tokens"]+u["imitation_tokens"] > 0) for u in updates)
    steps = sum(u["optimizer_steps"] for u in updates)
    assert all(s["step"].item() == steps for s in optimizer.state.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    resumed = train(
        case[0],
        path,
        config(),
        model=model,
        tokenizer=tokenizer,
        policy=Policy(),
        optimizer=optimizer,
        output=tmp_path / "continued",
        rounds=1,
        resume=result["checkpoint"],
    )
    assert resumed["round"] == 2
    steps += sum(u["optimizer_steps"] for u in resumed["metrics"]["updates"])
    assert all(s["step"].item() == steps for s in optimizer.state.values())
    import copy

    resumed_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    resumed_adam = copy.deepcopy(optimizer.state_dict())
    model = Tiny()
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-6)
    direct = train(
        case[0],
        path,
        config(),
        model=model,
        tokenizer=tokenizer,
        policy=Policy(),
        optimizer=optimizer,
        output=tmp_path / "uninterrupted",
        rounds=2,
    )
    assert direct["round"] == 2
    assert all(
        torch.equal(value, model.state_dict()[key])
        for key, value in resumed_weights.items()
    )
    for key, fields in resumed_adam["state"].items():
        for name, value in fields.items():
            assert torch.equal(value, optimizer.state_dict()["state"][key][name])
    changed = config()
    changed["episode"]["empty_probability"] = 0.5
    with pytest.raises(ValueError, match="configuration changed"):
        train(
            case[0],
            path,
            changed,
            model=model,
            tokenizer=tokenizer,
            policy=Policy(),
            output=tmp_path / "wrong",
            rounds=1,
            resume=resumed["checkpoint"],
        )
