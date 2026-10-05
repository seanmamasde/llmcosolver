"""Validated multi-action expert repairs; sampled only into the imitation objective."""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

from llmcosolver.ssset.domain.action import Action
from llmcosolver.ssset.domain.env import TreeEnvState, step_json
from llmcosolver.ssset.domain.prompt import build_messages
from llmcosolver.ssset.domain.solver import Solver


def shape_key(n, values):
    values = sorted(values)
    forward = tuple(x - values[0] for x in values)
    reflected = tuple(values[-1] - x for x in reversed(values))
    return n, min(forward, reflected)


def build_repair(n, initial, target, horizon):
    """Shortest-to-this-witness repair with displayed, correctly indexed actions."""
    target_values = tuple(target)
    Solver(n, target_values)  # Reject duplicates as well as invalid witnesses.
    target = set(target_values)
    distance = len(set(initial) ^ target)
    if not distance or distance > horizon:
        raise ValueError("repair must improve a root within its action horizon")
    if len(target) <= len(initial):
        raise ValueError("expert target must be strictly larger")
    state = TreeEnvState(
        Solver(n, initial),
        n,
        len(target),
        seed_size=len(initial),
        steps_remaining=horizon,
    )
    moves = []
    while set(state.solver.current) != target:
        extras = set(state.solver.current) - target
        kind = "REMOVE" if extras else "ADD"
        menu = state.solver.remove_options() if extras else state.solver.add_options()
        wanted = extras if extras else target - set(state.solver.current)
        messages = build_messages(state.solver, turns_remaining=state.steps_remaining)
        displayed = messages[-1]["content"]
        choices = [
            (i, x)
            for i, x in enumerate(menu)
            if x in wanted and f"{i} | {x} |" in displayed
        ]
        if not choices:
            raise ValueError("no target-directed action is displayed")
        index, value = choices[0]
        move = Action(kind, index)
        text = json.dumps({"action": kind, "id": index}, separators=(",", ":"))
        moves.append(
            {
                "messages": messages,
                "action": text,
                "value": value,
                "state": state.solver.current,
                "remaining": state.steps_remaining,
            }
        )
        outcome = step_json(state, move)
        if outcome.invalid or outcome.noop:
            raise AssertionError("expert repair failed environment validation")
        state = outcome.state
    assert len(moves) == distance and state.steps_remaining == horizon - distance
    return moves


class RepairReplay:
    def __init__(self, path: Path):
        path = Path(path)
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            self.trajectories = pq.read_table(path).to_pylist()
        else:
            with path.open() as handle:
                self.trajectories = [json.loads(line) for line in handle if line.strip()]
        if not self.trajectories:
            raise ValueError("empty repair replay")
        if any(
            not 5 <= row["n"] <= 120 or not row["moves"] for row in self.trajectories
        ):
            raise ValueError("repair replay must contain training-domain trajectories")

    @staticmethod
    def length_cap(step, origin):
        elapsed = step - origin
        return (
            7 if elapsed <= 10 else 15 if elapsed <= 20 else 25 if elapsed <= 30 else 40
        )

    def sample_indices(
        self, count, step, rank, origin=690, seed=1729, *, length_cap=None
    ):
        cap = self.length_cap(step, origin) if length_cap is None else length_cap
        by_n = {}
        for i, row in enumerate(self.trajectories):
            if len(row["moves"]) <= cap:
                by_n.setdefault(row["n"], []).append(i)
        if not by_n:
            raise ValueError(f"no repair trajectories within curriculum cap {cap}")
        rng = random.Random(seed + step * 100003 + rank * 997)
        ns = sorted(by_n)
        result = []
        for _ in range(count):
            trajectory = rng.choice(by_n[rng.choice(ns)])
            result.append(
                (trajectory, rng.randrange(len(self.trajectories[trajectory]["moves"])))
            )
        return result

    @lru_cache(maxsize=8192)
    def _tokenize(self, tokenizer, trajectory, action):
        from llmcosolver.ssset.train.batch import FlatBatchItem
        from llmcosolver.ssset.train.policy.loss import build_action_token_mask

        move = self.trajectories[trajectory]["moves"][action]
        ids, mask = build_action_token_mask(tokenizer, move["messages"], move["action"])
        return FlatBatchItem(
            ids.cpu(),
            mask.cpu(),
            advantage=0.0,
            rollout_logp_old=0.0,
            imitation_weight=1.0,
        )

    def batch(self, tokenizer, count, step, rank, origin=690, *, length_cap=None):
        return [
            self._tokenize(tokenizer, t, a)
            for t, a in self.sample_indices(
                count, step, rank, origin, length_cap=length_cap
            )
        ]


def retime_repair(row, horizon):
    """Adjust only budget observations; replay and preserve all expert states/actions."""
    from copy import deepcopy

    if horizon < len(row["moves"]):
        raise ValueError("new horizon cannot contain the expert trajectory")
    result = deepcopy(row)
    state = TreeEnvState(
        Solver(row["n"], row["initial"]),
        row["n"],
        len(row["target"]),
        seed_size=len(row["initial"]),
        steps_remaining=horizon,
    )
    for index, move in enumerate(result["moves"]):
        if (
            move["remaining"] != row["horizon"] - index
            or move["state"] != state.solver.current
        ):
            raise ValueError("inconsistent source expert state/budget")
        old = f"turns_remaining: {move['remaining']}"
        lines = move["messages"][-1]["content"].splitlines()
        if lines.count(old) != 1:
            raise ValueError("expert budget field is not uniquely identifiable")
        move["remaining"] = horizon - index
        move["messages"][-1]["content"] = "\n".join(
            f"turns_remaining: {move['remaining']}" if line == old else line
            for line in lines
        )
        action = json.loads(move["action"])
        menu = (
            state.solver.add_options()
            if action["action"] == "ADD"
            else state.solver.remove_options()
        )
        assert menu[action["id"]] == move["value"]
        outcome = step_json(state, Action(action["action"], action["id"]))
        assert not outcome.invalid and not outcome.noop
        state = outcome.state
    assert state.solver.current == sorted(row["target"])
    assert state.steps_remaining == horizon - len(row["moves"])
    result["horizon"] = horizon
    return result
