"""Manifest roots, deterministic curriculum sampling, and fixed-probe selection."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import SupportsInt

import pyarrow.parquet as pq

from llmcosolver.ssset.config import TrainConfig
from extremal.problems.salem_spencer.search.env import TreeEnvState
from extremal.problems.salem_spencer.search.solver import Solver

_MIXED_META_COLUMNS = ("cls", "required_removals", "remaining_gap")


@dataclass(frozen=True)
class RootMeta:
    """Static per-root curriculum metadata carried alongside each rollout root."""

    cls: str
    required_removals: int
    remaining_gap: int
    seed_size: int
    n: int


def _signal_prior(meta: RootMeta) -> float:
    """Static, data-derived warm start for a root's difficulty signal in ``[0, 1]``."""
    return meta.remaining_gap / max(1, meta.seed_size + meta.remaining_gap)


def load_roots(manifest_path: Path | str, train_cfg: TrainConfig) -> list[TreeEnvState]:
    """Read the RL manifest and build typed rollout roots for the configured n range."""
    states, _ = load_roots_with_meta(manifest_path, train_cfg)
    return states


def load_roots_with_meta(
    manifest_path: Path | str,
    train_cfg: TrainConfig,
    *,
    action_horizon: int | None = None,
) -> tuple[list[TreeEnvState], list[RootMeta]]:
    """Build rollout roots AND their static curriculum metadata for the n range."""
    path = Path(manifest_path)
    if action_horizon is not None and action_horizon < 1:
        raise ValueError("action_horizon override must be positive")
    if not path.exists():
        raise FileNotFoundError(f"RL manifest not found: {path}")
    available = set(pq.read_schema(path).names)
    has_meta = set(_MIXED_META_COLUMNS).issubset(available)
    columns = ["n", "state", "optimal_size", *(_MIXED_META_COLUMNS if has_meta else ())]
    table = pq.read_table(path, columns=columns)
    lo, hi = train_cfg.train_n_range
    roots: list[TreeEnvState] = []
    metas: list[RootMeta] = []
    for row in table.to_pylist():
        n = _coerce_int(row["n"])
        if n < lo or n > hi:
            continue
        optimal_size = _coerce_int(row["optimal_size"])
        if optimal_size <= 0:
            continue
        state = _coerce_int_tuple(row["state"])
        seed_size = len(state)
        if has_meta:
            cls = str(row["cls"])
            required_removals = _coerce_int(row["required_removals"])
            remaining_gap = _coerce_int(row["remaining_gap"])
        else:
            cls = "empty" if seed_size == 0 else "warm"
            required_removals = 0
            remaining_gap = optimal_size - seed_size
        roots.append(
            TreeEnvState(
                solver=Solver(n, state),
                n=n,
                optimal_size=optimal_size,
                seed_size=seed_size,
                steps_remaining=action_horizon
                if action_horizon is not None
                else _root_horizon(n, optimal_size),
            )
        )
        metas.append(
            RootMeta(
                cls=cls,
                required_removals=required_removals,
                remaining_gap=remaining_gap,
                seed_size=seed_size,
                n=n,
            )
        )
    if not roots:
        raise RuntimeError(
            f"no roots in {path} matched train_n_range={train_cfg.train_n_range}"
        )
    return roots, metas


def _root_horizon(n: int, optimal_size: int) -> int:
    """Per-root turn budget mirroring eval.turn_budget / sft_synth.turn_budget so the SFT warmstart and GRPO render identical turns_remaining for the same n (a fixed max_depth_H=16 starves large-n roots: n=115 needs ~28+ ADD moves)."""
    return max(8, math.ceil(n**0.65 * 4.0), optimal_size * 2 + 4)


def _select_probe_indices(
    root_meta: Sequence[RootMeta], num_probe: int
) -> tuple[int, ...]:
    """Deterministic class/n-stratified probe root selection (pure, rank-identical)."""
    if num_probe <= 0 or not root_meta:
        return ()
    order = sorted(
        range(len(root_meta)),
        key=lambda index: (
            root_meta[index].cls,
            root_meta[index].n,
            root_meta[index].seed_size,
            index,
        ),
    )
    if num_probe >= len(order):
        return tuple(order)
    span = len(order) - 1
    picks = (
        {
            order[round(position * span / (num_probe - 1))]
            for position in range(num_probe)
        }
        if num_probe > 1
        else {order[0]}
    )
    return tuple(sorted(picks))


def _weighted_root_draw(
    rng: random.Random,
    root_signal: Sequence[float],
    floor: float,
    group_size: int,
    allowed: frozenset[int] | None = None,
    scale: Sequence[float] | None = None,
) -> list[int]:
    """Draw ``group_size`` root indices weighted by ``signal + floor`` (with replacement)."""
    weights = [float(signal) + floor for signal in root_signal]
    if scale is not None:
        weights = [weight * float(s) for weight, s in zip(weights, scale, strict=True)]
    if allowed is not None:
        weights = [
            weight if index in allowed else 0.0 for index, weight in enumerate(weights)
        ]
    return rng.choices(range(len(root_signal)), weights=weights, k=group_size)


def _curriculum_stage(step: int, boundaries: Sequence[int]) -> int:
    """Curriculum stage index for ``step`` = the number of boundaries strictly below it."""
    stage = 0
    for boundary in boundaries:
        if step > int(boundary):
            stage += 1
    return stage


def _curriculum_active_indices(
    step: int, root_meta: Sequence[RootMeta], train_cfg: TrainConfig
) -> tuple[int, ...]:
    """Curriculum-eligible root indices for ``step`` (PURE, rank-deterministic, no RNG)."""
    n_roots = len(root_meta)
    if not train_cfg.curriculum_enabled or n_roots == 0:
        return tuple(range(n_roots))
    caps_r = train_cfg.curriculum_stage_max_removals
    caps_d = train_cfg.curriculum_stage_max_gap
    caps_n = train_cfg.curriculum_stage_max_n
    num_stages = len(caps_n)
    start_stage = min(
        _curriculum_stage(step, train_cfg.curriculum_stage_boundaries), num_stages - 1
    )
    for stage in range(start_stage, num_stages):
        cap_r = caps_r[stage]
        cap_d = caps_d[stage]
        cap_n = caps_n[stage]
        active = tuple(
            index
            for index, meta in enumerate(root_meta)
            if meta.required_removals <= cap_r
            and meta.remaining_gap <= cap_d
            and meta.n <= cap_n
        )
        if active:
            return active
    return tuple(range(n_roots))


def _root_difficulty_gap(
    leaf_lens: Iterable[int], optimal_size: int, seed_size: int, gap_mode: str
) -> float | None:
    """Mean feasible-leaf difficulty gap in ``[0, 1]`` for one root; ``None`` if no leaves."""
    lens = list(leaf_lens)
    if not lens or optimal_size <= 0:
        return None
    if gap_mode == "delta" and seed_size > 0:
        denom = optimal_size - seed_size
        if denom > 0:
            ratios = [(cur - seed_size) / denom for cur in lens]
        else:
            ratios = [1.0 if cur >= optimal_size else 0.0 for cur in lens]
    else:
        ratios = [cur / optimal_size for cur in lens]
    gap = 1.0 - (sum(ratios) / len(ratios))
    return min(1.0, max(0.0, gap))


def _per_class_delta_ratio(
    indices: Sequence[int],
    ratios: Sequence[float],
    meta: Sequence[RootMeta],
    gap_mode: str = "delta",
) -> dict[str, float]:
    """Mean observed delta-ratio per root class among THIS step's sampled roots."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for index, ratio in zip(indices, ratios, strict=True):
        cls = meta[index].cls
        sums[cls] = sums.get(cls, 0.0) + float(ratio)
        counts[cls] = counts.get(cls, 0) + 1
    label = "progress" if gap_mode == "delta" else "absolute"
    return {
        f"sampler/best_seen_{label}_ratio_{cls}": sums[cls] / counts[cls]
        for cls in sums
    }


def _coerce_int(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, SupportsInt):
        return int(value)
    if isinstance(value, str):
        return int(value)
    raise TypeError(f"cannot coerce integer from {type(value).__name__}")


def _coerce_int_tuple(value: object) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(int(item) for item in value)
    raise TypeError(f"cannot coerce state from {type(value).__name__}")
