"""Value-only tree backup: MARS (optimistic max) and MERS (discounted mean)."""

from __future__ import annotations

__all__ = ["backup", "q_value"]


def backup(child_values: list[float], rule: str, gamma: float) -> float:
    """Aggregate child credits: MARS=``max`` (gamma ignored), MERS=``gamma*mean``."""
    if rule not in {"max", "mean"}:
        raise ValueError(f"unknown backup rule: {rule!r}")
    if not child_values:
        return 0.0
    if rule == "max":
        return float(max(child_values))
    return float(gamma * (sum(child_values) / len(child_values)))


def q_value(child_values: list[float], gamma: float, rule: str) -> float:
    """Node value with no immediate shaping reward: ``backup(children)``."""
    return backup(child_values, rule, gamma)
