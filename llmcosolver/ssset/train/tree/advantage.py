"""Per-anchor Tree-GRPO advantage helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable

__all__ = [
    "combine",
    "count_zero_variance",
    "episode_advantage",
    "local_advantages",
]


def local_advantages(
    q_values: list[float], eps: float = 1e-6, normalize_std: bool = True
) -> list[float] | None:
    """Center (and optionally std-normalize) Q-values for one anchor's action group."""
    values = _clean_values(q_values)
    if not values:
        return None
    mean, std = _population_mean_std(values)
    if std < eps:
        return None
    if not normalize_std:
        return [value - mean for value in values]
    return [(value - mean) / (std + eps) for value in values]


def combine(
    a_local: float,
    a_episode: float,
    lambda_local: float,
    lambda_episode: float,
) -> float:
    """Combine local and optional episode-level advantages by fixed weights."""
    return lambda_local * a_local + lambda_episode * a_episode


def episode_advantage(episode_returns: list[float], eps: float = 1e-6) -> list[float]:
    """Normalize returns across rollouts of the same root."""
    values = _clean_values(episode_returns)
    if not values:
        return []
    mean, std = _population_mean_std(values)
    denominator = std + eps
    if std < eps or denominator == 0.0:
        return [0.0 for _ in values]
    return [(value - mean) / denominator for value in values]


def count_zero_variance(groups: Iterable[list[float]], eps: float = 1e-6) -> float:
    """Return the fraction of anchor groups skipped for zero local variance."""
    total = 0
    skipped = 0
    for group in groups:
        total += 1
        values = _clean_values(group)
        if not values:
            skipped += 1
            continue
        _, std = _population_mean_std(values)
        if std < eps or std + eps == 0.0:
            skipped += 1
    if total == 0:
        return 0.0
    return skipped / total


def _clean_values(values: list[float]) -> list[float]:
    cleaned = [float(value) for value in values]
    for value in cleaned:
        if not math.isfinite(value):
            raise ValueError(f"advantage values must be finite, got {value!r}")
    return cleaned


def _population_mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, math.sqrt(variance)
