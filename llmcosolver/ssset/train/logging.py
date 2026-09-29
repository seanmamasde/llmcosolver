# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportAny=false, reportExplicitAny=false
"""JSONL + optional wandb logging and tree metric aggregation."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, SupportsFloat, TextIO, cast

from torch import Tensor

from llmcosolver.ssset.config import SEARCH_PROTOCOL
from llmcosolver.ssset.train.tree.search import (
    TreeNode,
    best_seen_node,
    collect_tree_nodes,
)

from .metric_names import METRIC_DEFINITIONS, TREE_METRICS, wandb_metrics


@dataclass(slots=True)
class TreeRunLogger:
    """Main-process logger that mirrors every metric record to jsonl and wandb."""

    jsonl_path: Path
    project: str
    run_name: str
    enabled: bool
    wandb_enabled: bool
    step_metric: str = "progress/rollout_round"
    _file: TextIO | None = None
    _wandb_run: Any | None = None

    def init(self, config: Mapping[str, object]) -> None:
        if not self.enabled:
            return
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.jsonl_path.open("a", encoding="utf-8")
        if self.wandb_enabled:
            os.environ.setdefault("WANDB_MODE", "offline")
            import wandb

            self._wandb_run = wandb.init(
                project=self.project,
                name=self.run_name,
                config={
                    **config,
                    "search_protocol": SEARCH_PROTOCOL,
                    "metric_definitions": METRIC_DEFINITIONS,
                },
            )
            if getattr(self._wandb_run, "resumed", False):
                self._wandb_run.config.update(dict(config), allow_val_change=True)
            self._wandb_run.define_metric(self.step_metric)
            self._wandb_run.define_metric("*", step_metric=self.step_metric)
            self._wandb_run.define_metric(
                "probe_train_fixed/*",
                step_metric="probe_train_fixed/policy_completed_round",
            )
        print(f"JSONL_LOG_PATH {self.jsonl_path}", flush=True)

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        if not self.enabled or self._file is None:
            return
        record = {"step": int(step), "search_protocol": SEARCH_PROTOCOL}
        record.update({key: finite_float(value) for key, value in metrics.items()})
        self._file.write(json.dumps(record, sort_keys=True) + "\n")
        self._file.flush()
        if self._wandb_run is not None:
            self._wandb_run.log({self.step_metric: int(step), **wandb_metrics(metrics)})

    def log_tree_samples(
        self,
        step: int,
        samples: list[dict[str, object]],
        full_trees: list[dict[str, object]] | None = None,
    ) -> None:
        """Append best/worst tree move-paths (and optional full tree dumps) to ``<run>.trees.jsonl``, and mirror both to W&B as tables so every logged tree can be reconstructed from the W&B run alone (no shell access needed)."""
        if not self.enabled or not samples:
            return
        path = self.jsonl_path.parent / f"{self.jsonl_path.stem}.trees.jsonl"
        record: dict[str, object] = {"step": int(step), "samples": samples}
        if full_trees:
            record["full_trees"] = full_trees
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if self._wandb_run is None:
            return
        import wandb

        paths_table = wandb.Table(
            columns=[
                "step",
                "n",
                "optimal",
                "leaf_set_size",
                "leaf_credit",
                "path_json",
            ]
        )
        for sample in samples:
            paths_table.add_data(
                int(step),
                sample.get("n"),
                sample.get("optimal"),
                sample.get("leaf_set_size"),
                sample.get("leaf_credit"),
                json.dumps(sample.get("path", [])),
            )
        payload: dict[str, object] = {"trees/paths": paths_table}
        if full_trees:
            full_table = wandb.Table(
                columns=["step", "n", "optimal", "num_nodes", "tree_json"]
            )
            for tree in full_trees:
                nodes = tree.get("nodes", [])
                full_table.add_data(
                    int(step),
                    tree.get("n"),
                    tree.get("optimal"),
                    len(nodes) if isinstance(nodes, list) else None,
                    json.dumps(tree),
                )
            payload["trees/full"] = full_table
        self._wandb_run.log({self.step_metric: int(step), **payload})

    def finish(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
        if self._file is not None:
            self._file.close()
            self._file = None


def summarize_rollouts(root_nodes: Sequence[TreeNode]) -> dict[str, float]:
    """Equal-root metrics; the trainer gathers per-root records across all ranks."""
    rows = []
    for root in root_nodes:
        nodes = collect_tree_nodes(root)
        best = best_seen_node(root)
        size = len(best.state.solver.current)
        sampled = [
            node for node in nodes if node.parent is not None and not node.forced
        ]
        row = {
            "search/quality/best_seen_size_mean_over_roots": float(size),
            "search/quality/best_seen_gap_mean_over_roots": (
                root.state.optimal_size - size
            )
            / root.state.optimal_size,
            "search/quality/best_seen_first_depth_mean_over_roots": float(best.depth),
            "search/quality/strict_root_improvement_fraction": float(
                size > root.state.seed_size
            ),
            "search/quality/best_seen_return_mean_over_roots": root.credit,
            "search/protocol/invalid_or_noop_fraction_mean_over_roots": mean(
                [float(n.invalid or n.noop) for n in sampled]
            ),
            "search/learning/absolute_grpo_advantage_mean_over_roots": mean(
                [abs(n.advantage) for n in nodes if n.advantage is not None]
            ),
        }
        for name, value in root.last_metrics.items():
            if name.startswith("best_seen"):
                continue
            label = TREE_METRICS.get(
                name, "budget/" + name if name.startswith("stop_") else "tree/" + name
            )
            row[f"search/{label}_mean_over_roots"] = float(value)
        rows.append(row)
    return {key: mean([row[key] for row in rows]) for key in rows[0]} if rows else {}


def tree_content_samples(
    root_nodes: Sequence[TreeNode], max_trees: int = 2
) -> list[dict[str, object]]:
    """Dump best+worst root-to-leaf move paths per tree to surface failure modes."""
    samples: list[dict[str, object]] = []
    for root in root_nodes[:max_trees]:
        leaves = [node for node in collect_tree_nodes(root) if not node.children]
        if not leaves:
            continue
        leaves.sort(key=lambda node: node.credit, reverse=True)
        best = best_seen_node(root)
        for leaf in {id(best): best, id(leaves[-1]): leaves[-1]}.values():
            path: list[dict[str, object]] = []
            node: TreeNode | None = leaf
            while node is not None:
                path.append(
                    {
                        "depth": node.depth,
                        "set": list(node.state.solver.current),
                        "action": node.sampled_action_text.strip() or None,
                        "credit": round(float(node.credit), 4),
                        "advantage": None
                        if node.advantage is None
                        else round(float(node.advantage), 4),
                        "reason": node.leaf_reason,
                    }
                )
                node = node.parent
            path.reverse()
            samples.append(
                {
                    "n": root.state.n,
                    "optimal": root.state.optimal_size,
                    "leaf_set_size": len(leaf.state.solver.current),
                    "leaf_credit": round(float(leaf.credit), 4),
                    "path": path,
                }
            )
    return samples


def tree_full_dump(root: TreeNode) -> dict[str, object]:
    """Serialize ONE whole search tree (every node, parent links, sets, credits, advantages, q/visits, flags) into a JSON-safe dict from which the tree can be fully reconstructed -- the W&B-side ground truth for rollout debugging."""
    nodes = collect_tree_nodes(root)
    index = {id(node): position for position, node in enumerate(nodes)}
    dumped: list[dict[str, object]] = []
    for node in nodes:
        dumped.append(
            {
                "id": index[id(node)],
                "parent": None if node.parent is None else index.get(id(node.parent)),
                "depth": node.depth,
                "action": node.sampled_action_text.strip() or None,
                "set": list(node.state.solver.current),
                "credit": round(float(node.credit), 5),
                "advantage": None
                if node.advantage is None
                else round(float(node.advantage), 5),
                "q_value": round(float(node.q_value), 5),
                "visits": int(node.n_visits),
                "terminal": bool(node.terminal),
                "invalid": bool(node.invalid),
                "noop": bool(node.noop),
                "forced": bool(node.forced),
                "transposition": bool(node.transposition),
                "canonical": index.get(id(node.canonical))
                if node.canonical is not None
                else None,
                "expanded": node.expanded,
                "exhausted": node.exhausted,
                "expansion_attempts": node.expansion_attempts,
                "cutoff_reason": node.cutoff_reason,
                "steps_remaining": node.state.steps_remaining,
                "imitation_weight": node.imitation_weight,
                "continuation_value": node.continuation_value,
                "reason": node.leaf_reason,
            }
        )
    return {
        "search_protocol": SEARCH_PROTOCOL,
        "stop_reason": root.cutoff_reason,
        "best_seen_node": index[id(best_seen_node(root))],
        "n": root.state.n,
        "optimal": root.state.optimal_size,
        "seed_size": root.state.seed_size,
        "nodes": dumped,
    }


def aggregate_root_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Aggregate global per-root rows; pooled group fractions use their own denominators."""
    if not rows:
        return {"search/roots_evaluated_global": 0.0}
    result = {key: mean([row[key] for row in rows]) for key in rows[0]}
    groups = sum(
        row["search/learning/observed_group_count_mean_over_roots"] for row in rows
    )
    zero = sum(
        row["search/learning/zero_variance_observed_group_count_mean_over_roots"]
        for row in rows
    )
    result.update(
        {
            "search/roots_evaluated_global": float(len(rows)),
            "search/learning/observed_groups_global": groups,
            "search/learning/zero_variance_observed_group_fraction_global": zero
            / groups
            if groups
            else 0.0,
        }
    )
    return result


def config_dict(*configs: object) -> dict[str, object]:
    """Flatten dataclass configs into JSON/wandb-safe primitives."""
    merged: dict[str, object] = {}
    for config in configs:
        if not is_dataclass(config):
            continue
        raw = cast(dict[str, object], asdict(config))
        for key, value in raw.items():
            merged[key] = _json_safe(value)
    return merged


def mean(values: Sequence[float]) -> float:
    finite_values = [float(value) for value in values if math.isfinite(float(value))]
    if not finite_values:
        return 0.0
    return float(sum(finite_values) / len(finite_values))


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    center = mean(values)
    variance = sum((float(value) - center) ** 2 for value in values) / len(values)
    return center, math.sqrt(variance)


def finite_float(value: SupportsFloat | Tensor) -> float:
    if isinstance(value, Tensor):
        result = float(value.detach().cpu().item())
    else:
        result = float(value)
    if not math.isfinite(result):
        return 0.0
    return result


def _root_metric_mean(root_nodes: Sequence[TreeNode], key: str) -> float:
    return mean([float(root.last_metrics.get(key, 0.0)) for root in root_nodes])


def _json_safe(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value
