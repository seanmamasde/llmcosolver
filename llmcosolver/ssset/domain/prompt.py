"""Shared state-table prompts with bounded candidate feature computation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from .action import done_allowed as is_done_allowed
from .solver import AddCandidateFeatures, RemoveCandidateFeatures, Solver

__all__ = [
    "MAX_CANDIDATE_ROWS",
    "SYSTEM_PROMPT",
    "build_messages",
    "render_state",
]


MAX_CANDIDATE_ROWS: int = 32
_FULL_REMOVE = ContextVar("ssset_full_remove", default=False)


@contextmanager
def full_remove_menu():
    """Use complete REMOVE menus for evaluation; restore training mode on exit."""
    token = _FULL_REMOVE.set(True)
    try:
        yield
    finally:
        _FULL_REMOVE.reset(token)


SYSTEM_PROMPT: str = (
    "You are constructing a maximum-size Salem-Spencer set: a subset of "
    "{1,...,n} with no nontrivial 3-term arithmetic progression.\n"
    "At each turn, inspect the Markov state table and choose exactly one legal "
    "move. Use the candidate-table id, not the x value.\n"
    "Emit EXACTLY one JSON object and no other text. No markdown, no code "
    "fences, no explanation.\n"
    "Strict action contract:\n"
    '  {"action":"ADD","id":k}\n'
    '  {"action":"REMOVE","id":k}\n'
    '  {"action":"DONE"}\n'
    "DONE is legal only when the ADD menu is empty. The solver has already "
    "computed all numeric features; do not invent extra arithmetic."
)

_AddRow = tuple[int, AddCandidateFeatures]
_RemoveRow = tuple[int, RemoveCandidateFeatures]


def render_state(
    solver_state: Solver,
    turns_remaining: int | None = None,
    *,
    steps_remaining: int | None = None,
    max_candidate_rows: int = MAX_CANDIDATE_ROWS,
) -> str:
    """Render one stateless per-turn observation for ``solver_state``."""
    remaining = _resolve_turns_remaining(turns_remaining, steps_remaining)
    row_cap = _validate_row_cap(max_candidate_rows)
    add_rows = list(enumerate(solver_state.add_candidate_features(glb_row_cap=row_cap)))
    remove_rows = list(enumerate(solver_state.remove_candidate_features()))
    add_allowed_done = is_done_allowed(len(add_rows))
    done_text = "YES" if add_allowed_done else "NO"
    choice_set_size = len(add_rows) + len(remove_rows) + (1 if add_allowed_done else 0)
    shown_add_rows = _truncate_add_rows(add_rows, row_cap)
    shown_remove_rows = _truncate_remove_rows(remove_rows, row_cap)
    return "\n".join(
        [
            f"You are building a Salem-Spencer set on integers 1..{solver_state.n}.",
            f"current_set: {_json_list(solver_state.current)}",
            f"current_set_size: {len(solver_state.current)}",
            f"choice_set_size: {choice_set_size}",
            f"ADD_CANDIDATES (showing {len(shown_add_rows)}/{len(add_rows)}; id is full ADD menu index):",
            _format_add_table(shown_add_rows),
            f"REMOVE_CANDIDATES (showing {len(shown_remove_rows)}/{len(remove_rows)}; id is full REMOVE menu index):",
            _format_remove_table(shown_remove_rows),
            f"DONE allowed: {done_text}",
            f"turns_remaining: {remaining}",
            "Action?",
        ]
    )


def build_messages(
    solver_state: Solver,
    turns_remaining: int | None = None,
    *,
    steps_remaining: int | None = None,
    max_candidate_rows: int = MAX_CANDIDATE_ROWS,
) -> list[dict[str, str]]:
    """Return the shared two-message chat prompt for one Markov turn."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": render_state(
                solver_state,
                turns_remaining=turns_remaining,
                steps_remaining=steps_remaining,
                max_candidate_rows=max_candidate_rows,
            ),
        },
    ]


def _resolve_turns_remaining(
    turns_remaining: int | None,
    steps_remaining: int | None,
) -> int:
    if turns_remaining is None and steps_remaining is None:
        raise ValueError("turns_remaining is required")
    if turns_remaining is not None and steps_remaining is not None:
        turns = int(turns_remaining)
        steps = int(steps_remaining)
        if turns != steps:
            raise ValueError(
                f"turns_remaining ({turns}) and steps_remaining ({steps}) disagree"
            )
        remaining = turns
    elif turns_remaining is not None:
        remaining = int(turns_remaining)
    else:
        if steps_remaining is None:
            raise AssertionError("steps_remaining should have been narrowed")
        remaining = int(steps_remaining)
    if remaining < 0:
        raise ValueError(f"turns_remaining must be nonnegative, got {remaining}")
    return remaining


def _validate_row_cap(max_candidate_rows: int) -> int:
    row_cap = int(max_candidate_rows)
    if row_cap < 1:
        raise ValueError(f"max_candidate_rows must be >= 1, got {row_cap}")
    return row_cap


def _truncate_add_rows(rows: list[_AddRow], row_cap: int) -> list[_AddRow]:
    ranked = sorted(
        rows,
        key=lambda row: (
            row[1].add_damage,
            -row[1].greedy_completion_lb,
            row[1].conflict_degree,
            row[1].x,
            row[0],
        ),
    )
    return ranked[:row_cap]


def _truncate_remove_rows(rows: list[_RemoveRow], row_cap: int) -> list[_RemoveRow]:
    ranked = sorted(
        rows,
        key=lambda row: (
            -row[1].greedy_repair_lb,
            -row[1].reopened_count,
            row[1].x,
            row[0],
        ),
    )
    return ranked if _FULL_REMOVE.get() else ranked[:row_cap]


def _format_add_table(rows: Sequence[_AddRow]) -> str:
    header = "id | x | add_damage | greedy_completion_lb | conflict_degree | residues"
    if not rows:
        return f"{header}\n(none)"
    lines = [header]
    for row_id, features in rows:
        lines.append(
            " | ".join(
                [
                    str(row_id),
                    str(features.x),
                    str(features.add_damage),
                    str(features.greedy_completion_lb),
                    str(features.conflict_degree),
                    _format_residues(features.residues),
                ]
            )
        )
    return "\n".join(lines)


def _format_remove_table(rows: Sequence[_RemoveRow]) -> str:
    header = "id | x | reopened_count | greedy_repair_lb"
    if not rows:
        return f"{header}\n(none)"
    lines = [header]
    for row_id, features in rows:
        lines.append(
            " | ".join(
                [
                    str(row_id),
                    str(features.x),
                    str(features.reopened_count),
                    str(features.greedy_repair_lb),
                ]
            )
        )
    return "\n".join(lines)


def _format_residues(residues: tuple[int, ...]) -> str:
    return "(" + ",".join(str(value) for value in residues) + ")"


def _json_list(values: Sequence[object]) -> str:
    return json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))
