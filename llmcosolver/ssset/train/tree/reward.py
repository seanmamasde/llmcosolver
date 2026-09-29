"""Set-quality scoring; search owns best-seen and timing bookkeeping."""

from __future__ import annotations

import math
from collections.abc import Sequence

from llmcosolver.ssset.config import RewardConfig
from extremal.problems.salem_spencer.search.sizes import get_optimal_size


def leaf_reward(
    n: int,
    current: Sequence[int],
    invalid: bool,
    cfg: RewardConfig = RewardConfig(),  # noqa: B008
    seed_size: int = 0,
    *,
    phi_leaf: int | None = None,
    phi_root: int | None = None,
    optimum: int | None = None,
    steps_used: int = 0,
    horizon: int = 0,
) -> float:
    """Score one search leaf by the policy's own set size relative to the frontier."""
    if invalid:
        return (
            cfg.delta_infeasible
            if cfg.reward_mode in ("budget", "delta", "phi")
            else invalid_reward(cfg)
        )
    if cfg.reward_mode == "budget":
        if not 0 <= steps_used <= horizon:
            raise ValueError("steps_used must lie within the action horizon")
        gain = max(0, len(current) - seed_size)
        efficiency = (horizon - steps_used) / horizon if horizon > 0 else 0.0
        return float(gain) + (cfg.efficiency_bonus * efficiency if gain > 0 else 0.0)
    resolved = optimum if optimum is not None and optimum > 0 else get_optimal_size(n)
    if resolved is None or resolved <= 0:
        raise ValueError(
            f"no known optimum sz(n) for n={n} and no positive `optimum` supplied by the caller"
        )
    optimum = resolved
    if cfg.reward_mode == "phi":
        if phi_leaf is None or phi_root is None:
            raise ValueError("reward_mode='phi' requires phi_leaf and phi_root")
        denom = optimum - phi_root
        raw = (phi_leaf - phi_root) / denom if denom > 0 else float(phi_leaf - phi_root)
        c = cfg.delta_clip
        return max(-c, min(c, raw))
    if cfg.reward_mode == "delta":
        denom = optimum - seed_size
        raw = (
            (len(current) - seed_size) / denom
            if denom > 0
            else float(len(current) - seed_size)
        )
        c = cfg.delta_clip
        return max(-c, min(c, raw))
    rho = len(current) / optimum
    if cfg.reward_mode == "frontier":
        return cfg.feasible_base + _sigmoid(cfg.beta * (rho - cfg.rho0))
    if cfg.reward_mode == "convex":
        return cfg.feasible_base + rho + cfg.reward_convex_lambda * rho * rho
    return cfg.feasible_base + rho


def invalid_reward(cfg: RewardConfig = RewardConfig()) -> float:  # noqa: B008
    """Invalid-emission floor for historical absolute/frontier reward modes."""
    return cfg.invalid_reward


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid on a Python float."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)
