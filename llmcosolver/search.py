"""Environment-independent budgeted UCB search.

Path-local visits and prefix rewards are separate from shared continuation values.
All proposals retain their origin; synthetic edges never acquire fake logprobs.
"""

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field, replace

from .api import Proposal, SearchConfig
from .policies import action_candidates


@dataclass(eq=False)
class Node:
    env: object
    parent: "Node | None" = None
    proposal: Proposal | None = None
    children: list = field(default_factory=list)
    canonical: "Node | None" = None
    depth: int = 0
    visits: int = 1
    attempts: int = 0
    own: float = 0.0
    prefix: float = 0.0
    continuation: float = 0.0
    credit: float = 0.0
    invalid: bool = False
    terminal: bool = False
    exhausted: bool = False
    advantage: float = 0.0
    imitation_weight: float = 0.0


@dataclass
class SearchResult:
    root: Node
    best: Node
    nodes: list[Node]
    calls: int
    stop_reason: str
    raw_proposals: int
    duplicate_proposals: int

    @property
    def solution(self):
        return self.best.env.best_solution()

    def summary(self):
        info = self.root.env.info()
        return {
            "best_objective": self.best.env.info()["best_objective"],
            "initial_objective": self.root.env.info()["best_objective"],
            "calls": self.calls,
            "nodes": len(self.nodes),
            "max_depth": max(n.depth for n in self.nodes),
            "stop_reason": self.stop_reason,
            "raw_proposals": self.raw_proposals,
            "duplicate_proposals": self.duplicate_proposals,
            "solution": self.solution,
            "search_scope": info.get(
                "search_scope", (info.get("reference") or {}).get("scope")
            ),
            "reference": info.get("reference"),
            "problem_reference": info.get("problem_reference"),
        }

    def trace(self):
        index = {id(n): i for i, n in enumerate(self.nodes)}
        return [
            {
                "id": index[id(n)],
                "parent": index.get(id(n.parent)),
                "canonical": index.get(id(n.canonical)),
                "depth": n.depth,
                "remaining": n.env.state.remaining,
                "action": n.proposal.text if n.proposal else None,
                "origin": n.proposal.origin if n.proposal else None,
                "objective": n.env.info()["objective"],
                "credit": n.credit,
                "advantage": n.advantage,
                "imitation_weight": n.imitation_weight,
                "invalid": n.invalid,
            }
            for n in self.nodes
        ]


class TreeSearch:
    def __init__(self, config=SearchConfig()):
        self.config = config

    def run(self, env, policy, *, seed=17, deadline=None):
        import time

        cfg = self.config
        rng = random.Random(seed)
        initial = env.clone()
        initial.limit_budget(cfg.horizon)  # The true budget is also visible in prompts.
        horizon = initial.state.remaining
        seed_size = initial.info()["best_objective"]
        root = Node(initial, terminal=initial.state.terminated or not horizon)
        nodes = [root]
        cache = {initial.key(): root}
        levels = defaultdict(list, {0: [root]})
        focus = None
        focus_until = 0
        calls = raw_count = duplicates = 0
        stop = "expansion_budget"

        def used(node):
            # Turns spent, not tree depth: some environments make sub-decisions free.
            return horizon - node.env.state.remaining

        def resample(node):
            if not getattr(node.env, "action_exhaustive", True):
                return node.attempts < cfg.resamples
            seen = {c.proposal.action for c in node.children if not c.invalid}
            return node.attempts < cfg.resamples and any(
                a not in seen for a in action_candidates(node.env)
            )

        def visit(node):
            if (
                node.terminal
                or node.invalid
                or node.canonical is not None
                or node.exhausted
            ):
                return None
            if not node.env.state.remaining:
                node.exhausted = True
                return None
            retry = resample(node)
            if not node.attempts or retry and node.visits >= 2**node.attempts:
                return node
            ranked = sorted(
                node.children,
                key=lambda c: (
                    c.credit
                    + cfg.exploration
                    * math.sqrt(math.log(node.visits + 1) / (c.visits + 1))
                ),
                reverse=True,
            )
            for child in ranked:
                found = visit(child)
                if found is not None:
                    return found
            if retry:
                return node
            node.exhausted = True
            return None

        def backup():
            for depth in sorted(levels, reverse=True):
                for node in levels[depth]:
                    if node.canonical is None:
                        node.continuation = max(
                            [node.own, *[c.continuation for c in node.children]]
                        )
                for node in levels[depth]:
                    if node.canonical is not None:
                        node.continuation = node.canonical.continuation
                    node.credit = (
                        node.own
                        if node.invalid
                        else max(node.prefix, node.continuation)
                    )

        while calls < cfg.expansions:
            if deadline is not None and time.time() >= deadline:
                stop = "walltime_budget"
                break
            if len(nodes) >= cfg.max_nodes:
                stop = "node_budget"
                break
            node = focus
            focus = None
            if (
                node is None
                or node.terminal
                or node.canonical is not None
                or used(node) >= focus_until
            ):
                node = visit(root)
                if node is None:
                    stop = "sampled_frontier_exhausted"
                    break
                focus_until = min(horizon, used(node) + cfg.lookahead)
            raw = list(
                policy.propose(
                    node.env, cfg.children * cfg.overgenerate, rng.randrange(2**31)
                )
            )
            raw_count += len(raw)
            seen = {
                c.proposal.action
                if c.proposal.action is not None
                else c.proposal.text: c
                for c in node.children
            }
            fresh = []
            for sample in raw:
                if (
                    sample.action is not None
                    and node.env.parse_action(sample.text) != sample.action
                ):
                    sample = replace(sample, action=None)
                key = sample.action if sample.action is not None else sample.text
                if key in seen:
                    duplicates += 1
                    old = seen[key]
                    if (
                        isinstance(old, Node)
                        and old.proposal.origin == "synthetic"
                        and sample.origin == "policy"
                    ):
                        old.proposal = sample
                    continue
                seen[key] = sample
                fresh.append(sample)
            selected = fresh[: cfg.children]
            legal = action_candidates(node.env)
            for kind in cfg.force_kinds:
                options = [
                    a for a in legal if node.env.action_dict(a)["action"] == kind
                ]

                def has_kind(sample):
                    if sample.action in options:
                        return True
                    return (
                        sample.action is not None
                        and not getattr(node.env, "action_exhaustive", True)
                        and node.env.is_legal(sample.action)
                        and node.env.action_dict(sample.action)["action"] == kind
                    )

                if any(has_kind(s) for s in selected):
                    continue
                observed = next((s for s in fresh if has_kind(s)), None)
                if observed is not None:
                    selected.append(observed)
                else:
                    choices = [
                        a
                        for a in options
                        if not any(c.proposal.action == a for c in node.children)
                    ]
                    if choices:
                        a = choices[0]
                        selected.append(
                            Proposal(
                                a,
                                json.dumps(
                                    node.env.action_dict(a), separators=(",", ":")
                                ),
                                "synthetic",
                            )
                        )
            new = []
            for sample in selected:
                if len(nodes) >= cfg.max_nodes:
                    break
                child_env = node.env.clone()
                _, _, terminated, truncated, info = child_env.step(
                    sample.action if sample.action is not None else -1
                )
                invalid = bool(info["invalid_action"])
                child = Node(
                    child_env,
                    parent=node,
                    proposal=sample,
                    depth=node.depth + 1,
                    invalid=invalid,
                    terminal=invalid or terminated or truncated,
                )
                gain = max(0, info["objective"] - seed_size)
                child.own = (
                    cfg.invalid_reward
                    if invalid
                    else gain
                    + (
                        cfg.efficiency_bonus * (horizon - used(child)) / horizon
                        if gain
                        else 0
                    )
                )
                child.prefix = max(node.prefix, child.own)
                if not child.terminal:
                    key = child_env.key()
                    if key in cache:
                        child.canonical = cache[key]
                    else:
                        cache[key] = child
                nodes.append(child)
                node.children.append(child)
                levels[child.depth].append(child)
                new.append(child)
            calls += 1
            node.attempts += 1
            backup()
            current = node
            while current is not None:
                current.visits += 1
                current = current.parent
            viable = [c for c in new if not c.terminal and c.canonical is None]
            if viable:
                focus = max(viable, key=lambda c: (c.credit, c.env.info()["objective"]))
        backup()
        for node in nodes:
            observed = [c for c in node.children if c.proposal.origin == "policy"]
            values = [c.credit for c in observed]
            mean = sum(values) / len(values) if values else node.prefix
            std = (
                math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
                if values
                else 0.0
            )
            for child in observed:
                child.advantage = (child.credit - mean) / (std + 1e-8) if std else 0.0
            baseline = max(node.prefix, mean)
            for child in node.children:
                if child.proposal.origin == "synthetic" and not child.invalid:
                    child.imitation_weight = min(1.0, max(0.0, child.credit - baseline))
        best = max(
            (n for n in nodes if not n.invalid),
            key=lambda n: (n.env.info()["best_objective"], -n.depth),
        )
        return SearchResult(root, best, nodes, calls, stop, raw_count, duplicates)


def search(env, policy, config=SearchConfig(), **kwargs):
    return TreeSearch(config).run(env, policy, **kwargs)
