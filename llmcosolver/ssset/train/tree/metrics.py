"""Metrics helpers for torch-free rollout trees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .search import TreeNode

__all__ = ["MetricValue", "RolloutStats", "build_metrics"]

type MetricValue = float | int


@dataclass(slots=True)
class RolloutStats:
    """Mutable counters used only to build rollout metrics."""

    total_proposed: int = 0
    invalid_json_samples: int = 0
    parsed_actions: int = 0
    remove_actions: int = 0
    noop_actions: int = 0
    created_children: int = 0
    ancestor_revisits: int = 0
    expansion_calls: int = 0
    lookahead_calls: int = 0
    resample_calls: int = 0
    empty_expansions: int = 0
    done_while_addable: int = 0
    advantage_groups: int = 0
    zero_variance_groups: int = 0
    duplicate_samples: int = 0
    forced_children: int = 0


def build_metrics(
    nodes: Sequence[TreeNode], stats: RolloutStats
) -> dict[str, MetricValue]:
    """Summarize one rollout tree using the metric names consumed by training."""
    branching = [len(node.children) for node in nodes if node.children]
    depths = [node.depth for node in nodes]
    return {
        "total_nodes": len(nodes),
        "tree_average_branching_factor": _mean(branching),
        "tree_mean_node_depth": _mean(depths),
        "tree_max_depth": max(depths, default=0),
        "tree_mean_leaf_depth": _mean(
            [node.depth for node in nodes if not node.children]
        ),
        "unique_set_count": len(
            {(node.state.n, tuple(node.state.solver.current)) for node in nodes}
        ),
        "unique_budget_state_count": len(
            {
                (
                    node.state.n,
                    tuple(node.state.solver.current),
                    node.state.steps_remaining,
                )
                for node in nodes
            }
        ),
        "transposition_fraction": _safe_div(
            sum(node.transposition for node in nodes), max(0, len(nodes) - 1)
        ),
        "unexpanded_frontier_nodes": sum(
            not (
                node.terminal
                or node.invalid
                or node.noop
                or node.transposition
                or node.exhausted
            )
            and not node.expanded
            for node in nodes
        ),
        "expansion_calls": stats.expansion_calls,
        "lookahead_expansion_fraction": _safe_div(
            stats.lookahead_calls, stats.expansion_calls
        ),
        "resample_calls": stats.resample_calls,
        "empty_expansion_fraction": _safe_div(
            stats.empty_expansions, stats.expansion_calls
        ),
        "ancestor_revisit_fraction": _safe_div(
            stats.ancestor_revisits, stats.created_children
        ),
        "grpo_samples": sum(node.advantage is not None for node in nodes),
        "imitation_samples": sum(node.imitation_weight > 0 for node in nodes),
        "grpo_group_count": stats.advantage_groups,
        "zero_variance_grpo_group_count": stats.zero_variance_groups,
        "raw_proposal_count": stats.total_proposed,
        "invalid_json_action_rate": _safe_div(
            stats.invalid_json_samples, stats.total_proposed
        ),
        "remove_action_usage_fraction": _safe_div(
            stats.remove_actions, stats.parsed_actions
        ),
        "noop_action_fraction": _safe_div(stats.noop_actions, stats.parsed_actions),
        "done_while_addable_violation_rate": _safe_div(
            stats.done_while_addable,
            stats.parsed_actions,
        ),
        "zero_variance_group_fraction": _safe_div(
            stats.zero_variance_groups,
            stats.advantage_groups,
        ),
        "duplicate_sample_fraction": _safe_div(
            stats.duplicate_samples, stats.total_proposed
        ),
        "forced_children_fraction": _safe_div(
            stats.forced_children, stats.created_children
        ),
    }


def _mean(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _safe_div(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)
