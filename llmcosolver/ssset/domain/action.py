"""Strict JSON menu-index actions and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import cast

__all__ = [
    "ADD",
    "DONE",
    "REMOVE",
    "Action",
    "ParseError",
    "done_allowed",
    "parse_action_json",
    "validate_action",
]

ADD = "ADD"
REMOVE = "REMOVE"
DONE = "DONE"

_VALID_KINDS = frozenset({ADD, REMOVE, DONE})
_INDEXED_KINDS = frozenset({ADD, REMOVE})


@dataclass(frozen=True)
class Action:
    kind: str
    id: int | None = None


@dataclass(frozen=True)
class ParseError:
    reason: str


def _strip_single_code_fence(text: str) -> str:
    stripped = text.strip()
    if not (
        stripped.startswith("```") and stripped.endswith("```") and len(stripped) >= 6
    ):
        return stripped
    inner = stripped[3:-3]
    newline_idx = inner.find("\n")
    first_line = inner if newline_idx == -1 else inner[:newline_idx]
    if first_line.strip().lower() in ("", "json"):
        inner = "" if newline_idx == -1 else inner[newline_idx + 1 :]
    return inner.strip()


def parse_action_json(text: str) -> Action | ParseError:
    payload = _strip_single_code_fence(text)
    if not payload:
        return ParseError("empty_input")
    try:
        parsed = cast("object", json.loads(payload))
    except (ValueError, TypeError):
        return ParseError("not_json")
    if not isinstance(parsed, dict):
        return ParseError("not_object")
    obj = cast("dict[str, object]", parsed)
    if "action" not in obj:
        return ParseError("missing_action")
    kind = obj["action"]
    if not isinstance(kind, str):
        return ParseError("action_not_string")
    if kind not in _VALID_KINDS:
        return ParseError("unknown_action")
    keys = set(obj.keys())
    if kind == DONE:
        if "id" in obj:
            return ParseError("done_with_id")
        if keys != {"action"}:
            return ParseError("extra_keys")
        return Action(DONE, None)
    if "id" not in obj:
        return ParseError("missing_id")
    if keys != {"action", "id"}:
        return ParseError("extra_keys")
    raw_id = obj["id"]
    if isinstance(raw_id, bool) or not isinstance(raw_id, int):
        return ParseError("id_not_int")
    return Action(kind, raw_id)


def validate_action(
    action: Action,
    add_menu_len: int,
    remove_menu_len: int,
    done_allowed: bool,
) -> tuple[bool, str]:
    if action.kind == ADD:
        if action.id is None or action.id < 0 or action.id >= add_menu_len:
            return (False, "add_index_out_of_range")
        return (True, "ok")
    if action.kind == REMOVE:
        if action.id is None or action.id < 0 or action.id >= remove_menu_len:
            return (False, "remove_index_out_of_range")
        return (True, "ok")
    if action.kind == DONE:
        if done_allowed:
            return (True, "ok")
        return (False, "done_while_addable")
    return (False, "unknown_action")


def done_allowed(add_menu_len: int) -> bool:
    return add_menu_len == 0
