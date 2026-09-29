"""Action serialization, menu visibility and rule-demonstration replay."""

import json
import re
import sys

from extremal.problems.salem_spencer.search.action import (
    ADD,
    DONE,
    ParseError,
    parse_action_json,
)
from extremal.problems.salem_spencer.search.env import (
    TreeEnvState,
    legal_actions,
    step_json,
)
from extremal.problems.salem_spencer.search.sizes import get_optimal_size
from extremal.problems.salem_spencer.search.solver import Solver


def _action_json(action):
    if action.kind == DONE:
        return json.dumps({"action": DONE}, separators=(",", ":"))
    return json.dumps(
        {"action": action.kind, "id": int(action.id)}, separators=(",", ":")
    )


def replay_validate(rows):
    try:
        for index, row in enumerate(rows):
            _replay_one(row, index)
        print(f"replay_validate: {len(rows)}/{len(rows)} legal")
        return (len(rows), len(rows))
    except Exception as exc:
        print(f"replay_validate FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


def _replay_one(row, index):
    assert len(row) == 3, (
        f"row {index}: expected [system,user,assistant], got {len(row)}"
    )
    assert [m["role"] for m in row] == ["system", "user", "assistant"], (
        f"row {index}: bad roles"
    )
    n, current, turns = _parse_user_state(row[1]["content"])
    state = TreeEnvState(
        Solver(n, current),
        n,
        optimal_size=int(get_optimal_size(n) or max(1, len(current))),
        steps_remaining=turns,
    )
    parsed = parse_action_json(row[2]["content"])
    assert not isinstance(parsed, ParseError), (
        f"row {index}: unparseable action {parsed}"
    )
    assert parsed in legal_actions(state), (
        f"row {index}: illegal action {parsed} for set {current}"
    )
    assert _action_visible(parsed, row[1]["content"]), (
        f"row {index}: action {parsed} not in rendered menu"
    )
    assert not step_json(state, parsed).invalid, (
        f"row {index}: env rejected action {parsed}"
    )


def _parse_user_state(content):
    match = re.search(r"integers 1\.\.(\d+)", content)
    assert match is not None, "cannot parse n from user content"
    current = tuple(int(x) for x in json.loads(_line_after(content, "current_set: ")))
    return int(match.group(1)), current, int(_line_after(content, "turns_remaining: "))


def _line_after(content, prefix):
    for line in content.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    raise AssertionError(f"missing line {prefix!r}")


def _action_visible(action, content):
    if action.kind == DONE:
        return "DONE allowed: YES" in content
    if action.id is None:
        return False
    section = "ADD_CANDIDATES" if action.kind == ADD else "REMOVE_CANDIDATES"
    stop = "REMOVE_CANDIDATES" if action.kind == ADD else "DONE allowed:"
    return action.id in _visible_ids(content, section, stop)


def _visible_ids(content, section, stop):
    ids = set()
    in_section = False
    for line in content.splitlines():
        if line.startswith(section):
            in_section = True
            continue
        if in_section and line.startswith(stop):
            break
        if in_section:
            head = line.split("|", 1)[0].strip()
            if head.isdigit():
                ids.add(int(head))
    return ids
