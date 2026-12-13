"""The extension surface: an environment, a proposer, and explicit search budgets."""

from dataclasses import dataclass
from numbers import Integral
import math
from typing import Protocol


class Environment(Protocol):
    state: object  # immutable state exposing remaining and terminated

    def clone(self): ...
    def limit_budget(self, turns): ...
    def key(self): ...
    def candidate_actions(self): ...  # May be nonexhaustive for structured actions.
    def is_legal(self, action): ...
    def step(self, action): ...
    def info(self): ...
    def messages(self, candidate_limit=64): ...
    def parse_action(self, text): ...
    def action_dict(self, action): ...
    def best_solution(self): ...


@dataclass(frozen=True)
class Proposal:
    action: int | str | None
    text: str
    origin: str = "policy"  # policy, baseline, or synthetic
    prompt_ids: tuple[int, ...] = ()
    token_ids: tuple[int, ...] = ()
    old_logprobs: tuple[float, ...] = ()

    def __post_init__(self):
        if self.action is not None and (
            isinstance(self.action, bool)
            or not isinstance(self.action, (Integral, str))
        ):
            raise ValueError(
                "action must be an integer, canonical JSON string, or None"
            )
        if self.origin not in {"policy", "baseline", "synthetic"}:
            raise ValueError("unknown proposal origin")
        if self.old_logprobs and len(self.old_logprobs) != len(self.token_ids):
            raise ValueError("old logprobs must align with generated tokens")
        if any(not math.isfinite(x) for x in self.old_logprobs):
            raise ValueError("nonfinite behavior logprob")


class Policy(Protocol):
    def propose(self, env: Environment, count: int, seed: int) -> list[Proposal]: ...


@dataclass(frozen=True)
class SearchConfig:
    horizon: int = 192
    lookahead: int = 80  # Maximum charged turns AND inference calls per focus window.
    children: int = 8
    expansions: int = 960
    resamples: int = 2
    overgenerate: int = 3
    max_nodes: int = 12288
    exploration: float = 0.4
    policy_prior: bool = False
    frontier_from_root: bool = False
    repair_planning: bool = False
    efficiency_bonus: float = 0.25
    invalid_reward: float = -1.0
    force_kinds: tuple[str, ...] = ("ADD", "REMOVE", "SIGN", "COMMIT", "DELETE")
    follow_proposal_order: bool = False

    def __post_init__(self):
        if any(
            type(x) is not int or x < 1
            for x in (
                self.horizon,
                self.lookahead,
                self.children,
                self.expansions,
                self.resamples,
                self.overgenerate,
                self.max_nodes,
            )
        ):
            raise ValueError("search budgets must be positive integers")
        if self.max_nodes < 2 or self.exploration < 0 or self.efficiency_bonus < 0:
            raise ValueError("invalid search configuration")
        if type(self.frontier_from_root) is not bool:
            raise ValueError("frontier_from_root must be a boolean")
        if type(self.repair_planning) is not bool:
            raise ValueError("repair_planning must be a boolean")
        if not all(
            math.isfinite(x)
            for x in (self.exploration, self.efficiency_bonus, self.invalid_reward)
        ):
            raise ValueError("nonfinite search parameter")
