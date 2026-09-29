"""One resumable-in-memory search state machine shared by train and eval."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace

from llmcosolver.ssset.config import RewardConfig, TreeConfig, require_mars_backup
from extremal.problems.salem_spencer.search.action import ADD
from extremal.problems.salem_spencer.search.env import (
    TreeEnvState,
    anchor_key,
    is_ancestor_cycle,
)

from .metrics import build_metrics
from .search import (
    Messages,
    MoveSample,
    TreeNode,
    _assign_advantages,
    _assign_credit,
    _backprop_path,
    _build_expansion_request,
    _expand_with_samples,
    _preexisting_terminal_reason,
    _RolloutRuntime,
    _sample_key,
    _select,
    best_seen_node,
)


@dataclass(frozen=True, slots=True, eq=False)
class ExpansionRequest:
    node: TreeNode
    messages: Messages
    request_k: int


class TreeSearchSession:
    """Pause at generation boundaries; count model expansion calls, not failed selections."""

    def __init__(
        self,
        root_state: TreeEnvState,
        tree_cfg: TreeConfig,
        reward_cfg: RewardConfig | None = None,
        normalize_std: bool = True,
    ) -> None:
        reward_cfg = reward_cfg or RewardConfig()
        if reward_cfg.reward_mode == "budget":
            require_mars_backup(tree_cfg)
        state = replace(
            root_state,
            steps_remaining=min(root_state.steps_remaining, tree_cfg.max_depth_H),
            seed_size=len(root_state.solver.current),
        )
        reason = _preexisting_terminal_reason(state)
        self.root = TreeNode(state, terminal=bool(reason), leaf_reason=reason)
        self.runtime = _RolloutRuntime(
            tree_cfg, reward_cfg, {anchor_key(state): self.root}, [self.root]
        )
        self.expansion_count = 0
        self.pending: ExpansionRequest | None = None
        self.finished = False
        self.normalize_std = normalize_std
        _assign_credit(self.root, tree_cfg, reward_cfg, self.runtime.phi_cache)

    def next_request(self) -> ExpansionRequest | None:
        if self.finished:
            return None
        if self.pending is not None:
            return self.pending
        if self.expansion_count >= self.runtime.tree_cfg.expansions:
            self.runtime.stop_reason = "expansion_budget"
            self._finish()
            return None
        node = _select(self.root, self.runtime)
        if node is None:
            self._finish()
            return None
        messages, request_k = _build_expansion_request(node, self.runtime)
        self.pending = ExpansionRequest(node, messages, request_k)
        return self.pending

    def consume(self, request: ExpansionRequest, samples: Sequence[MoveSample]) -> None:
        if self.finished or request is not self.pending:
            raise RuntimeError(
                "expansion request is not pending for this tree-search session"
            )
        _expand_with_samples(request.node, list(samples), self.runtime)
        self.expansion_count += 1
        _assign_credit(
            self.root,
            self.runtime.tree_cfg,
            self.runtime.reward_cfg,
            self.runtime.phi_cache,
        )
        _backprop_path(request.node, request.node.credit)
        if request.node.depth + 1 < self.runtime.focus_until_depth:
            candidates = [
                child
                for child in request.node.children
                if not (
                    child.terminal
                    or child.invalid
                    or child.noop
                    or child.transposition
                    or child.exhausted
                    or child.expanded
                )
            ]
            counts = Counter(_sample_key(sample) for sample in samples)
            original = set(self.root.state.solver.current)
            perturbing = set(request.node.state.solver.current) <= original

            def rank(child: TreeNode) -> tuple[float, bool, bool, int]:
                # Prefer a real continuation over immediately undoing a perturbation.
                restores_only = (
                    child.sampled_action.kind == ADD
                    and set(child.state.solver.current) <= original
                )
                return (
                    child.credit,
                    not is_ancestor_cycle(child.state),
                    not (perturbing and restores_only),
                    counts[_sample_key(child)],
                )

            self.runtime.focus = max(candidates, key=rank, default=None)
        self.pending = None

    def _finish(self) -> None:
        if self.finished:
            return
        _assign_credit(
            self.root,
            self.runtime.tree_cfg,
            self.runtime.reward_cfg,
            self.runtime.phi_cache,
        )
        _assign_advantages(self.root, self.runtime, self.normalize_std)
        self.root.cutoff_reason = self.runtime.stop_reason
        self.root.last_metrics = build_metrics(
            self.runtime.all_nodes, self.runtime.stats
        )
        best = best_seen_node(self.root)
        self.root.last_metrics.update(
            {
                "best_seen_size": len(best.state.solver.current),
                "best_seen_first_depth": best.depth,
                "best_seen_remaining_actions": best.state.steps_remaining,
                "search_action_horizon": self.root.state.steps_remaining,
                "stop_node_budget": int(self.runtime.stop_reason == "node_budget"),
                "stop_expansion_budget": int(
                    self.runtime.stop_reason == "expansion_budget"
                ),
                "stop_frontier_exhausted": int(
                    self.runtime.stop_reason == "sampled_frontier_exhausted"
                ),
            }
        )
        self.finished = True
