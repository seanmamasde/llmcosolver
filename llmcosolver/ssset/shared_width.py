"""The sealed block-menu decoder as a fixed-cardinality environment for shared TreeSearch."""

import math
import random
from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from threading import Event

from extremal.problems.salem_spencer.blocks import physical_path

from ..api import Proposal
from ..search import search
from .block_search import LETTERS, Budget, candidate_menu, prompt
from .width_search import _standardize, checked, checksum, width

MENU_LIMITS = ("windows", "offsets", "cover_nodes", "defect", "primitive_probes")


@dataclass(frozen=True)
class WidthState:
    points: tuple[int, ...]
    best: tuple[int, ...]
    remaining: int
    terminated: bool = False


class WidthEnv:
    # The decoder shortlists legal edits from a larger mathematical action space.
    action_exhaustive = False

    def __init__(
        self, document, horizon=192, credits=Budget.credits, menu_limits=None, *, input_sha256=None, pair_repair=True
    ):
        values = document.get("root") if isinstance(document, dict) else document
        if not isinstance(values, list) or not values:
            raise ValueError(
                "--input requires a nonempty JSON list of integer coordinates or an object with a root list"
            )
        self.root = checked(values)
        if type(horizon) is not int or horizon < 1 or type(credits) is not int or credits < 1:
            raise ValueError("positive path and aggregate edit budgets required")
        self.initial_width = width(self.root)
        self.credits = credits
        self.input_sha256 = input_sha256
        self._edit_cap_reached = None
        self.state = WidthState(self.root, self.root, horizon, len(self.root) == 1)
        budget = Budget(**(menu_limits or {}))
        root = self.root

        @lru_cache(maxsize=128)
        def menu(points):
            if len(root) == 2 and not pair_repair:
                # Pre-pair CLI archives exposed an empty menu at a two-point root.
                return [], {"retained_blocks": 0, "shortlisted_layouts": 0}, None
            return candidate_menu(root, points, budget)

        self._menu = menu  # Clones with the same coordinates share the geometry screen.

    def clone(self):
        return copy(self)

    def limit_budget(self, turns):
        if turns < 0:
            raise ValueError("negative edit budget")
        self.state = replace(self.state, remaining=min(turns, self.state.remaining))

    def key(self):
        return self.root, self.state

    def menu(self, aggregate_remaining=None):
        if aggregate_remaining == 0 or (
            self._edit_cap_reached is not None and self._edit_cap_reached.is_set()
        ):
            return (), {"skipped_aggregate_edit_cap": 1}, None
        return self._menu(self.state.points)

    def parse_action(self, text):
        if isinstance(text, str) and len(text) == 1 and text in LETTERS[: len(self.menu()[0])]:
            return text
        return None

    def action_dict(self, action):
        move = self.menu()[0][LETTERS.index(action)]
        return {"action": move.token[0], "letter": action, "token": move.token}

    def is_legal(self, action):
        if self.state.terminated or not self.state.remaining or self.parse_action(action) is None:
            return False
        return self.menu()[0][LETTERS.index(action)].cost <= self.state.remaining

    def candidate_actions(self, *, aggregate_remaining=None):
        if self.state.terminated or not self.state.remaining:
            return []
        return [
            letter
            for letter, move in zip(LETTERS, self.menu(aggregate_remaining)[0])
            if move.cost <= self.state.remaining
        ]

    def messages(self, candidate_limit=64, *, primitive_credits=None):
        # Letter identities in an already sealed menu must survive budget filtering.
        left = self.state.remaining if primitive_credits is None else primitive_credits
        return [{"role": "user", "content": prompt(self.root, self.state.points, self.menu()[0], left)}]

    def best_solution(self):
        return list(self.state.best)

    def info(self):
        current = width(self.state.points)
        best = width(self.state.best)
        complete = len(self.state.points) == len(self.root)
        return {
            "objective": self.initial_width - current if complete else 0,
            "best_objective": self.initial_width - best,
            "k": len(self.root),
            "current_size": len(self.state.points),
            "initial_width": self.initial_width,
            "current_width": current,
            "best_width": best,
            "exact_k": complete,
            "search_scope": "fixed_cardinality_within_supplied_interval",
        }

    def step(self, action):
        if self.state.terminated or not self.state.remaining:
            raise RuntimeError("width-repair episode ended")
        if not self.is_legal(action):
            self.state = replace(self.state, terminated=True)
            return (
                self.state,
                0,
                True,
                False,
                dict(**self.info(), invalid_action=True, edits=[], edit_cost=0),
            )
        move = self.menu()[0][LETTERS.index(action)]
        prior = self.state
        points = checked(move.state)
        edits = physical_path(prior.points, points)
        if (
            len(edits) != move.cost
            or points[0] < self.root[0]
            or points[-1] > self.root[-1]
            or len(points) > len(self.root)
        ):
            raise ValueError("block decoder returned an inconsistent physical edit")
        best = (
            points if len(points) == len(self.root) and width(points) < width(prior.best) else prior.best
        )
        self.state = WidthState(points, best, prior.remaining - len(edits))
        info = dict(**self.info(), invalid_action=False, edits=edits, edit_cost=len(edits))
        return self.state, width(prior.best) - width(best), False, not self.state.remaining, info

    def score_menu(self, moves, strategy, logits, seed, count, path_left, total_left):
        scores, offered = rank_choices(moves, strategy, logits, seed, count, path_left, total_left)
        return scores, offered, {}

    def verify_menu(self, event, spent, seed, children):
        """Replay the available physical choices and ranking from the recorded logits."""
        import json

        from ..search_trace import json_value

        left = self.credits - spent
        # A recorded full screen can also be replayed after exhaustion.
        moves, stats, blocked = self.menu(
            left if event["solver"].get("skipped_aggregate_edit_cap") else None
        )
        assert event["path_remaining"] == self.state.remaining and event["aggregate_remaining"] == left
        assert event["letters"] == LETTERS[: len(moves)]
        encoded = json.loads(json.dumps(moves, default=json_value))
        # Early block-menu-v1 traces predate exposing the coordinate that attains one-fill width.
        if event["choices"] and 'refill' not in event["choices"][0]:
            for row in encoded:
                row.pop('refill', None)
        assert event["choices"] == encoded
        assert event["solver"] == stats and event["first_blocked"] == json.loads(json.dumps(blocked))
        scores, offered, extra = self.score_menu(
            moves, event["strategy"], event["logits"], seed, children, self.state.remaining, left
        )
        # Python versions differ in accumulation of floating-point sums. The resulting
        # action letters must still agree exactly, as must all integer costs and origins.
        assert len(event["scores"]) == len(scores) and all(
            math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-13)
            for a, b in zip(event["scores"], scores, strict=True)
        )
        assert event["offered"] == offered
        for key, value in extra.items():
            if key == 'original_scores':
                assert len(value) == len(event[key]) and all(math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-13) for a, b in zip(value, event[key], strict=True))
            else:
                assert event[key] == value

    def report(self, root, spent, forwards, config):
        best = width(self.state.best)
        return {
            "k": len(self.root),
            "initial_width": self.initial_width,
            "best_width": best,
            "width_gain": self.initial_width - best,
            "input_coordinates": list(self.root),
            "input_sha256": self.input_sha256,
            "coordinate_sha256": checksum(self.state.best),
            "aggregate_edit_budget": self.credits,
            "primitive_edits": spent,
            "path_edit_budget": root.state.remaining,
            "best_path_edits": root.state.remaining - self.state.remaining,
            "expansion_budget": config["expansions"],
            "children_per_call": config["children"],
            "model_forwards": forwards,
        }


def rank_choices(moves, strategy, logits, seed, count, path_left, total_left):
    geom = [move.rank for move in moves]
    if logits is not None and strategy != "block-menu-v1":
        raise ValueError("control menu has model logits")
    if not any(move.cost <= min(path_left, total_left) for move in moves):
        if logits is not None:
            raise ValueError("unexpected logits for an unaffordable menu")
        return [], []
    if strategy == "block-menu-v1":
        if logits is None or len(logits) != len(moves) or not all(math.isfinite(x) for x in logits):
            raise ValueError("invalid block-menu logits")
        scores = [
            0.7 * x + (1 - 0.7) * y
            for x, y in zip(_standardize(logits), _standardize(geom), strict=True)
        ]
    elif strategy == "random":
        rng = random.Random(seed)
        scores = [rng.random() for _ in moves]
    elif strategy == "greedy":
        scores = geom
    else:
        raise ValueError(f"unknown block-menu strategy {strategy}")
    return scores, affordable_letters(moves, scores, count, path_left, total_left)


def affordable_letters(moves, scores, count, path_left, total_left):
    offered = []
    for i in sorted(range(len(moves)), key=lambda i: (-scores[i], moves[i].cost, i)):
        cost = moves[i].cost
        if cost <= path_left and cost <= total_left:
            offered.append(LETTERS[i])
            total_left -= cost
            if len(offered) == count:
                break
    return offered


class WidthPolicy:
    def __init__(self, strategy="greedy", *, scorer=None, context=8192):
        if strategy not in ("greedy", "random", "block-menu-v1") or (strategy == "block-menu-v1") != (
            scorer is not None
        ):
            raise ValueError(
                "block-menu-v1 requires its next-letter scorer; the controls use geometry or seeded order"
            )
        if type(context) is not int or context < 1:
            raise ValueError("positive model context required")
        self.strategy, self.scorer, self.context = strategy, scorer, context
        self._run = None

    def search(self, env, config, *, seed=17, trace=None):
        """Return the shared SearchResult and its width/physical-cost summary."""
        if self._run is not None:
            raise RuntimeError("this width policy already has an active search")
        run = self._run = _WidthAccounting(trace)
        try:
            # The decoder ranks unique menu entries once. Only budgeted choices may produce edges.
            config = replace(config, force_kinds=(), overgenerate=1, resamples=1)
            initial = env.clone()
            initial._edit_cap_reached = run.edit_cap_reached
            result = search(initial, self, config, seed=seed, trace=run)
            return result, run.summary
        finally:
            run.edit_cap_reached.clear()  # Returned nodes keep their path-local menus for later replay.
            self._run = None

    def propose(self, env, count, seed):
        if self._run is None:
            raise RuntimeError("use WidthPolicy.search to charge the aggregate edit budget")
        moves, stats, blocked = env.menu()
        path_left, total_left = env.state.remaining, env.credits - self._run.spent
        left = min(path_left, total_left)
        logits = letter_ids = None
        trace = self._run.trace
        if self.scorer is not None and any(move.cost <= left for move in moves):
            import torch

            from ..backends import ContextBudgetExceeded

            messages = env.messages(primitive_credits=left)
            ids = self.scorer.encode_text(messages[0]["content"])
            if trace is not None:
                trace(
                    "prompt",
                    messages=messages,
                    prompt_ids=ids,
                    candidate_limit=len(LETTERS),
                    message_options={"primitive_credits": left},
                    context=self.context,
                    new_tokens=1,
                    fits_context=len(ids) + 1 <= self.context,
                )
            if len(ids) + 1 > self.context:
                raise ContextBudgetExceeded("full sealed block menu exceeds --context")
            with torch.inference_mode():
                logits = self.scorer.logits([ids], [len(moves)])[0, : len(moves)].tolist()
            self._run.forwards += 1
            letter_ids = self.scorer.letters[: len(moves)].tolist()
        scores, offered, extra = env.score_menu(moves, self.strategy, logits, seed, count, path_left, total_left)
        if trace is not None:
            trace(
                "menu_scores",
                strategy=self.strategy,
                letters=LETTERS[: len(moves)],
                choices=moves,
                solver=stats,
                first_blocked=blocked,
                path_remaining=path_left,
                aggregate_remaining=total_left,
                logits=logits,
                scores=scores,
                offered=offered,
                letter_ids=letter_ids,
                adapter_sha256=getattr(self, "adapter_sha256", None),
                **extra,
            )
        if logits is not None:
            # Deterministic ranking supplies actual token IDs but no sampling logprobs for PPO.
            prompt_ids = tuple(ids)
            return [
                Proposal(letter, letter, "policy", prompt_ids, (letter_ids[LETTERS.index(letter)],))
                for letter in offered
            ]
        return [Proposal(letter, letter, "baseline") for letter in offered]


class _WidthAccounting:
    """Debit only actual TreeSearch transitions, including alias arrivals, across all branches."""

    def __init__(self, trace):
        self.trace = trace
        self.edit_cap_reached = Event()
        self.spent = self.forwards = 0

    def snapshot(self, nodes):
        self.nodes = nodes
        if self.trace is not None:
            self.trace.snapshot(nodes)

    def __call__(self, event, **data):
        if event == "search_start":
            self.config = data["config"]
        elif event == "transition":
            self.spent += data["info"]["edit_cost"]
            if self.spent > self.nodes[0].env.credits:
                raise ValueError("aggregate primitive edit budget exceeded")
            if self.spent == self.nodes[0].env.credits:
                self.edit_cap_reached.set()
            data["aggregate_edits_after"] = self.spent
        elif event == "search_end":
            best = self.nodes[data["best"]].env
            details = best.report(self.nodes[0].env, self.spent, self.forwards, self.config)
            self.summary = data["summary"] = {**data["summary"], **details}
        if self.trace is not None:
            self.trace(event, **data)
