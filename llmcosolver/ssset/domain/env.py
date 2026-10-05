"""Budgeted ADD/REMOVE transitions over an incremental AP-free solver."""

from __future__ import annotations

from dataclasses import dataclass

from .action import ADD, DONE, REMOVE, Action, done_allowed, validate_action
from .solver import Solver

__all__ = [
    "AnchorKey",
    "SetKey",
    "StepOutcome",
    "TreeEnvState",
    "anchor_key",
    "is_ancestor_cycle",
    "legal_actions",
    "set_key",
    "step_json",
]

SetKey = tuple[int, ...]
AnchorKey = tuple[int, SetKey, int]


@dataclass(frozen=True)
class TreeEnvState:
    """Budgeted state; histories are diagnostics, not transition constraints."""

    solver: Solver
    n: int
    optimal_size: int
    seed_size: int = 0
    steps_remaining: int = 0
    path_set_hashes: tuple[SetKey, ...] = ()
    last_moves: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.n != self.solver.n:
            raise ValueError(
                f"state n={self.n} does not match solver n={self.solver.n}"
            )
        if self.optimal_size <= 0:
            raise ValueError(f"optimal_size must be positive, got {self.optimal_size}")
        if self.seed_size < 0:
            raise ValueError(f"seed_size must be nonnegative, got {self.seed_size}")
        if self.steps_remaining < 0:
            raise ValueError(
                f"steps_remaining must be nonnegative, got {self.steps_remaining}"
            )
        object.__setattr__(
            self,
            "path_set_hashes",
            tuple(tuple(int(x) for x in key) for key in self.path_set_hashes),
        )
        object.__setattr__(
            self, "last_moves", tuple(str(move) for move in self.last_moves)
        )


_NOOP_REASONS = frozenset({"add_index_out_of_range", "remove_index_out_of_range"})


@dataclass(frozen=True)
class StepOutcome:
    """Result of one JSON action applied to a ``TreeEnvState``."""

    state: TreeEnvState
    action: Action
    terminal: bool
    invalid: bool
    reason: str
    chosen_value: int | None = None
    add_options: tuple[int, ...] = ()
    remove_options: tuple[int, ...] = ()
    noop: bool = False

    @property
    def valid(self) -> bool:
        return not self.invalid


def set_key(state: TreeEnvState) -> SetKey:
    """Return the hashable set-only key for ``state``."""
    return tuple(state.solver.current)


def anchor_key(state: TreeEnvState) -> AnchorKey:
    """Return the transposition-cache key: set plus remaining budget."""
    return (state.n, set_key(state), state.steps_remaining)


def is_ancestor_cycle(state: TreeEnvState) -> bool:
    """Return whether the current set revisits an ancestor set on this path."""
    return set_key(state) in state.path_set_hashes


def legal_actions(state: TreeEnvState) -> list[Action]:
    """Enumerate menu-index actions, masking DONE until no ADD remains."""
    if state.steps_remaining <= 0:
        return []
    add_options = state.solver.add_options()
    remove_options = state.solver.remove_options()
    actions = [Action(ADD, idx) for idx in range(len(add_options))]
    actions.extend(Action(REMOVE, idx) for idx in range(len(remove_options)))
    if done_allowed(len(add_options)):
        actions.append(Action(DONE, None))
    return actions


def step_json(state: TreeEnvState, action: Action) -> StepOutcome:
    """Validate and apply one strict-JSON ``Action`` to a copied solver state."""
    add_options = tuple(state.solver.add_options())
    remove_options = tuple(state.solver.remove_options())
    if state.steps_remaining <= 0:
        exhausted = _next_state(
            state,
            solver=state.solver.clone(),
            steps_remaining=0,
            path_set_hashes=state.path_set_hashes,
            last_move=_format_move(action, None, "no_steps_remaining"),
        )
        return StepOutcome(
            state=exhausted,
            action=action,
            terminal=True,
            invalid=True,
            reason="no_steps_remaining",
            add_options=add_options,
            remove_options=remove_options,
        )
    action_is_valid, validation_reason = validate_action(
        action,
        add_menu_len=len(add_options),
        remove_menu_len=len(remove_options),
        done_allowed=done_allowed(len(add_options)),
    )
    next_steps = max(0, state.steps_remaining - 1)
    if not action_is_valid:
        if validation_reason in _NOOP_REASONS:
            budget_exhausted = next_steps == 0
            noop_state = _next_state(
                state,
                solver=state.solver.clone(),
                steps_remaining=next_steps,
                path_set_hashes=state.path_set_hashes,
                last_move=f"{action.kind} id={action.id} noop:{validation_reason}",
            )
            return StepOutcome(
                state=noop_state,
                action=action,
                terminal=budget_exhausted,
                invalid=False,
                reason="budget_exhausted" if budget_exhausted else validation_reason,
                add_options=add_options,
                remove_options=remove_options,
                noop=True,
            )
        invalid_state = _next_state(
            state,
            solver=state.solver.clone(),
            steps_remaining=next_steps,
            path_set_hashes=state.path_set_hashes,
            last_move=_format_move(action, None, validation_reason),
        )
        return StepOutcome(
            state=invalid_state,
            action=action,
            terminal=True,
            invalid=True,
            reason=validation_reason,
            add_options=add_options,
            remove_options=remove_options,
        )
    if action.kind == DONE:
        done_state = _next_state(
            state,
            solver=state.solver.clone(),
            steps_remaining=next_steps,
            path_set_hashes=state.path_set_hashes,
            last_move="DONE",
        )
        return StepOutcome(
            state=done_state,
            action=action,
            terminal=True,
            invalid=False,
            reason="done",
            add_options=add_options,
            remove_options=remove_options,
        )
    next_solver = state.solver.clone()
    parent_path = state.path_set_hashes + (set_key(state),)
    chosen_value: int
    if action.kind == ADD:
        if action.id is None:
            return _invalid_after_solver_guard(
                state, action, add_options, remove_options, next_steps
            )
        chosen_value = add_options[action.id]
        try:
            next_solver.add(chosen_value)
        except ValueError:
            return _invalid_after_solver_guard(
                state, action, add_options, remove_options, next_steps
            )
    elif action.kind == REMOVE:
        if action.id is None:
            return _invalid_after_solver_guard(
                state, action, add_options, remove_options, next_steps
            )
        chosen_value = remove_options[action.id]
        try:
            next_solver.remove(chosen_value)
        except ValueError:
            return _invalid_after_solver_guard(
                state, action, add_options, remove_options, next_steps
            )
    else:
        return _invalid_after_solver_guard(
            state, action, add_options, remove_options, next_steps
        )
    next_state = _next_state(
        state,
        solver=next_solver,
        steps_remaining=next_steps,
        path_set_hashes=parent_path,
        last_move=_format_move(action, chosen_value, "ok"),
    )
    cycle = is_ancestor_cycle(next_state)
    budget_exhausted = next_steps == 0
    terminal = budget_exhausted
    reason = (
        "budget_exhausted"
        if budget_exhausted
        else "ancestor_revisit"
        if cycle
        else "ok"
    )
    return StepOutcome(
        state=next_state,
        action=action,
        terminal=terminal,
        invalid=False,
        reason=reason,
        chosen_value=chosen_value,
        add_options=add_options,
        remove_options=remove_options,
    )


def _next_state(
    state: TreeEnvState,
    *,
    solver: Solver,
    steps_remaining: int,
    path_set_hashes: tuple[SetKey, ...],
    last_move: str,
) -> TreeEnvState:
    return TreeEnvState(
        solver=solver,
        n=state.n,
        optimal_size=state.optimal_size,
        seed_size=state.seed_size,
        steps_remaining=steps_remaining,
        path_set_hashes=path_set_hashes,
        last_moves=state.last_moves + (last_move,),
    )


def _format_move(action: Action, chosen_value: int | None, reason: str) -> str:
    if action.kind == DONE:
        return "DONE" if reason in {"ok", "done"} else f"DONE invalid:{reason}"
    if chosen_value is None:
        return f"{action.kind} id={action.id} invalid:{reason}"
    return f"{action.kind} id={action.id} value={chosen_value}"


def _invalid_after_solver_guard(
    state: TreeEnvState,
    action: Action,
    add_options: tuple[int, ...],
    remove_options: tuple[int, ...],
    steps_remaining: int,
) -> StepOutcome:
    invalid_state = _next_state(
        state,
        solver=state.solver.clone(),
        steps_remaining=steps_remaining,
        path_set_hashes=state.path_set_hashes,
        last_move=_format_move(action, None, "solver_transition_failed"),
    )
    return StepOutcome(
        state=invalid_state,
        action=action,
        terminal=True,
        invalid=True,
        reason="solver_transition_failed",
        add_options=add_options,
        remove_options=remove_options,
    )
