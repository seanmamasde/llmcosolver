"""Completion parsing at the evaluation boundary."""

from extremal.problems.salem_spencer.search.action import (
    Action,
    ParseError,
    parse_action_json,
)


class MoveSample:
    __slots__ = ("action", "logp_old", "parse_error", "text")

    def __init__(self, text, logp_old, action, parse_error):
        self.text = text
        self.logp_old = logp_old
        self.action = action
        self.parse_error = parse_error


def parse_move_sample(text):
    match parse_action_json(text):
        case Action() as action:
            return MoveSample(text, 0.0, action, None)
        case ParseError(reason=reason):
            return MoveSample(text, 0.0, None, reason)
    raise AssertionError("unrecognized action parser result")
