import json
from types import SimpleNamespace

import pytest

from extremal.problems.salem_spencer.search.action import Action, parse_action_json
from extremal.problems.salem_spencer.search.env import (
    TreeEnvState,
    legal_actions,
    step_json,
)
from extremal.problems.salem_spencer.search.solver import Solver
from llmcosolver.ssset.config import TreeConfig
from llmcosolver.ssset.preset import training_config
from llmcosolver.ssset.train.repair import build_repair, retime_repair, RepairReplay
from llmcosolver.ssset.train.tree.search import (
    best_seen_node,
    collect_tree_nodes,
    rollout_tree,
)
from llmcosolver.ssset.eval.chain import augment, dynamic_window


def test_repair_requires_real_action_horizon():
    cantor = [1 + sum(3**i for i in range(5) if bits & (1 << i)) for bits in range(32)]
    initial, target = [2 * x for x in cantor[:21]], [2 * x + 1 for x in cantor[:22]]
    results = []
    for budget in (40, 64):
        oracle = Solver(185, initial)
        moves = iter([("REMOVE", x) for x in initial] + [("ADD", x) for x in target])

        def propose(messages, k):
            kind, value = next(moves)
            menu = oracle.remove_options() if kind == "REMOVE" else oracle.add_options()
            action = Action(kind, menu.index(value))
            oracle.remove(value) if kind == "REMOVE" else oracle.add(value)
            return [
                SimpleNamespace(
                    action=action,
                    logp_old=0.0,
                    parse_error=None,
                    text=json.dumps({"action": kind, "id": action.id}),
                )
            ]

        root = rollout_tree(
            propose,
            TreeEnvState(
                Solver(185, initial), 185, 22, seed_size=21, steps_remaining=budget
            ),
            TreeConfig(
                expansions=43,
                k_children=1,
                lookahead_depth=64,
                max_depth_H=64,
                max_nodes_per_tree=64,
                max_expansions_per_node=1,
                force_action_diversity=False,
            ),
        )
        nodes = collect_tree_nodes(root)
        assert all(node.depth + node.state.steps_remaining == budget for node in nodes)
        results.append(
            (
                len(best_seen_node(root).state.solver.current),
                max(node.depth for node in nodes),
            )
        )
    assert results == [(21, 40), (22, 43)]


def test_repair_retiming_and_sampling(tmp_path):
    initial = [2, 5, 10, 17, 20, 25, 26, 28, 49, 53, 55, 56, 58, 64, 65, 68, 69]
    target = sorted(set(initial) - {20} | {4, 12, 13, 23})
    row = dict(
        n=69,
        initial=initial,
        target=target,
        horizon=24,
        moves=build_repair(69, initial, target, 24),
    )
    updated = retime_repair(row, 192)
    assert len(updated["moves"]) == 5
    state = TreeEnvState(Solver(69, initial), 69, 20, steps_remaining=192)
    for i, (before, after) in enumerate(
        zip(row["moves"], updated["moves"], strict=True)
    ):
        assert before["action"] == after["action"] and before["state"] == after["state"]
        assert after["remaining"] == 192 - i
        action = parse_action_json(after["action"])
        assert action in legal_actions(state)
        state = step_json(state, action).state
    assert state.solver.current == target
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(updated) + "\n")
    replay = RepairReplay(path)
    a = replay.sample_indices(64, 911, 0, origin=0, length_cap=40)
    assert a == replay.sample_indices(64, 911, 0, origin=0, length_cap=40)
    assert a != replay.sample_indices(64, 911, 1, origin=0, length_cap=40)


def test_rule_examples_are_legal_without_answer_targets():
    pytest.importorskip("pyarrow")
    from llmcosolver.ssset.data.rules import build

    rows = build(12, (5, 7, 11), 3, 1)
    assert {r["demonstrated_kind"] for r in rows} == {"ADD", "REMOVE", "DONE"}
    for row in rows:
        action = parse_action_json(row["messages"][-1]["content"])
        state = TreeEnvState(
            Solver(row["n"], row["state"]),
            row["n"],
            row["n"],
            steps_remaining=row["turns_remaining"],
        )
        assert action in legal_actions(state)
        assert "optimal_size" not in row


def test_partial_windows_and_seed_augmentation():
    assert dynamic_window(10, 100, 30)["full_window_completed"]
    assert not dynamic_window(90, 100, 30)["run"]
    clipped = dynamic_window(90, 100, 30, True)
    assert (
        clipped["run"]
        and not clipped["full_window_completed"]
        and clipped["end_epoch"] == 100
    )
    seeds = augment(9, [[1, 2, 4]])
    assert all(Solver(9, values).current == list(values) for values in seeds)
    assert seeds == sorted(seeds, key=lambda s: (-len(s), s))


def test_preset_is_lazy_and_uses_separate_expert_update():
    cfg = training_config("base", "roots", "repair", "out")
    assert cfg["loss_cfg"].ppo_epochs == 2
    runtime = cfg["runtime_cfg"]
    assert (
        runtime.repair_examples_per_rank,
        runtime.repair_coef,
        runtime.repair_length_cap,
        runtime.root_action_horizon,
    ) == (64, 1.0, 40, 192)
    assert cfg["train_cfg"].group_size_G == 32
    assert not cfg["train_cfg"].curriculum_enabled


def test_chain_worker_records_full_and_partial_targets_with_cpu_bridge(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    import os
    import sys
    from llmcosolver.ssset.eval import chain, batch

    epoch = [100.0]

    def sleep(seconds):
        epoch[0] += max(0, seconds)

    monkeypatch.setattr(
        chain, "time", SimpleNamespace(time=lambda: epoch[0], sleep=sleep)
    )
    monkeypatch.setattr(
        os,
        "environ",
        {
            **os.environ,
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
            "CUDA_VISIBLE_DEVICES": "0",
            "TG_CUDA_VISIBLE_DEVICES_PINNED": "0",
        },
    )
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, **kw: json.dumps(messages)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            LLM=lambda **kw: SimpleNamespace(generate=lambda *a, **kw: []),
            SamplingParams=lambda **kw: SimpleNamespace(**kw),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.lora.request", SimpleNamespace(LoRARequest=lambda *a: None)
    )
    observed = []

    def run_batch(engine, tokenizer, lora, tasks, config, **kwargs):
        epoch[0] += 15
        observed.append(tasks)
        assert kwargs["require_all_remove_candidates"] and config.max_depth_H == 192
        kwargs["trace"].write('{"event":"stub"}\n')
        rows = []
        for task, seed in tasks:
            rows.append(
                dict(
                    n=task["n"],
                    best_sets=[task["state"]],
                    gap=0.0,
                    target_reached=True,
                    full_tree={"stop_reason": "walltime_budget", "nodes": []},
                )
            )
        return {"roots": rows, "seconds": 15.0, "generated_tokens": 4}

    monkeypatch.setattr(batch, "run_batch", run_batch)
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps({"sets": [[1, 2, 4]]}))
    bridges = tmp_path / "bridges"
    bridges.mkdir()
    (bridges / "n_9.json").write_text(json.dumps({"sets": [[1, 2, 4, 8, 9]]}))
    session = tmp_path / "sessions/run1"
    session.mkdir(parents=True)
    args = SimpleNamespace(
        output=tmp_path,
        seeds=seeds,
        model="base",
        adapter="adapter",
        checkpoint=910,
        targets=[8, 10],
        bridges=bridges,
        deadline=428,
        seconds_per_n=10,
        accept_partial_tail=True,
        free_gib=0,
        wandb=False,
    )
    chain.worker(args, 0, 1, session)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["completed_targets"] == [8]
    assert set(summary["partial_targets"]) == {"10"}
    assert summary["targets"]["8"]["full_window_completed"]
    assert not summary["partial_targets"]["10"]["full_window_completed"]
    assert summary["partial_targets"]["10"]["predecessor_best_size"] == 5
    assert len(observed) == 2 and all(len(tasks) == 4 for tasks in observed)
    assert observed[0][0][0]["cohort"] == "chain_8" and observed[0][0][1] == 1729
    assert (session / "shard0/completed.json").is_file()
