"""Compatibility feature policy over the shared incremental AP-free state."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from extremal.problems.salem_spencer.state import (
    IncrementalSet,
    completion_mask,
    completion_partners,
)

__all__ = [
    "ADD_FEATURE_MODULI",
    "AddCandidateFeatures",
    "RemoveCandidateFeatures",
    "Solver",
    "completion_partners",
    "greedy_fill",
]


ADD_FEATURE_MODULI: tuple[int, ...] = (3, 5, 7)


@dataclass(frozen=True)
class AddCandidateFeatures:
    x: int
    add_damage: int
    greedy_completion_lb: int
    conflict_degree: int
    residues: tuple[int, ...]


@dataclass(frozen=True)
class RemoveCandidateFeatures:
    x: int
    reopened_count: int
    greedy_repair_lb: int


class Solver(IncrementalSet):
    """Mutable AP-free construction state with incremental addability checks."""

    def __init__(self, n: int, initial: Iterable[int] = ()) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        initial_values = sorted(int(v) for v in initial)
        if len(initial_values) != len(set(initial_values)):
            raise ValueError(f"initial set contains duplicates: {initial_values}")
        super().__init__(int(n), initial_values)

    def is_addable(self, x: int) -> bool:
        return 1 <= x <= self.n and x not in self._value_set and self.bad[x] == 0

    def add(self, v: int) -> None:
        v = int(v)
        self._validate_in_bounds(v)
        if v in self._value_set:
            raise ValueError(f"value already present: {v}")
        if self.bad[v] != 0:
            raise ValueError(f"value would create a 3-AP: {v}")
        super().add(v)

    def remove(self, v: int) -> None:
        v = int(v)
        self._validate_in_bounds(v)
        if v not in self._value_set:
            raise ValueError(f"value not present: {v}")
        super().remove(v)

    def add_damage(self, x: int) -> int:
        self._validate_add_candidate(x)
        currently_addable = set(self.add_options())
        damaged = self._affected_addable_values(x, currently_addable)
        return len(damaged)

    def greedy_completion_lb(self, x: int) -> int:
        self._validate_add_candidate(x)
        candidate = self.clone()
        candidate.add(x)
        return len(_greedy_fill_solver(candidate))

    def conflict_degree(self, x: int) -> int:
        self._validate_in_bounds(x)
        conflicts: set[int] = set()
        for a in self._values:
            for y in completion_partners(a, x, self.n):
                if y != x and y not in self._value_set:
                    conflicts.add(y)
        return len(conflicts)

    def residues(self, x: int) -> tuple[int, ...]:
        self._validate_in_bounds(x)
        return tuple(x % mod for mod in ADD_FEATURE_MODULI)

    def reopened_count(self, x: int) -> int:
        self._validate_remove_candidate(x)
        decrements = self._removal_decrements(x)
        reopened = 0
        for y, decrement in decrements.items():
            if y in self._value_set:
                continue
            new_count = self.bad[y] - decrement
            if self.bad[y] > 0 and new_count == 0:
                reopened += 1
        return reopened

    def greedy_repair_lb(self, x: int) -> int:
        self._validate_remove_candidate(x)
        candidate = self.clone()
        candidate.remove(x)
        return len(_greedy_fill_solver(candidate))

    def add_candidate_features(
        self, glb_row_cap: int | None = None
    ) -> list[AddCandidateFeatures]:
        """Per-option ADD features, one row per ``add_options()`` entry in menu order (so callers can use the list index as the menu ``id``)."""
        options = self.add_options()
        if glb_row_cap is None or len(options) <= glb_row_cap:
            return [
                AddCandidateFeatures(
                    x=x,
                    add_damage=self.add_damage(x),
                    greedy_completion_lb=self.greedy_completion_lb(x),
                    conflict_degree=self.conflict_degree(x),
                    residues=self.residues(x),
                )
                for x in options
            ]
        damages = [self.add_damage(x) for x in options]
        eligible = set(
            sorted(range(len(options)), key=lambda i: (damages[i], options[i]))[
                :glb_row_cap
            ]
        )
        return [
            AddCandidateFeatures(
                x=x,
                add_damage=damage,
                greedy_completion_lb=(
                    self.greedy_completion_lb(x) if index in eligible else 0
                ),
                conflict_degree=self.conflict_degree(x),
                residues=self.residues(x),
            )
            for index, (x, damage) in enumerate(zip(options, damages, strict=True))
        ]

    def remove_candidate_features(self) -> list[RemoveCandidateFeatures]:
        return [
            RemoveCandidateFeatures(
                x=x,
                reopened_count=self.reopened_count(x),
                greedy_repair_lb=self.greedy_repair_lb(x),
            )
            for x in self.remove_options()
        ]

    def greedy_completion(self) -> list[int]:
        return _greedy_fill_solver(self.clone())

    def _affected_addable_values(self, x: int, currently_addable: set[int]) -> set[int]:
        damaged: set[int] = set()
        for a in self._values:
            for y in completion_partners(a, x, self.n):
                if y != x and y in currently_addable:
                    damaged.add(y)
        return damaged

    def _removal_decrements(self, x: int) -> dict[int, int]:
        decrements: dict[int, int] = {}
        for a in self._values:
            if a == x:
                continue
            for y in completion_partners(a, x, self.n):
                decrements[y] = decrements.get(y, 0) + 1
        return decrements

    def _validate_in_bounds(self, x: int) -> None:
        if not 1 <= x <= self.n:
            raise ValueError(f"value out of bounds for 1..{self.n}: {x}")

    def _validate_add_candidate(self, x: int) -> None:
        self._validate_in_bounds(x)
        if x in self._value_set:
            raise ValueError(f"value already present: {x}")
        if self.bad[x] != 0:
            raise ValueError(f"value is not addable: {x}")

    def _validate_remove_candidate(self, x: int) -> None:
        self._validate_in_bounds(x)
        if x not in self._value_set:
            raise ValueError(f"value is not removable: {x}")


def greedy_fill(n: int, current: Iterable[int] = ()) -> list[int]:
    """Return a deterministic greedy completion of ``current`` within ``1..n``."""
    solver = Solver(n, current)
    return _greedy_fill_solver(solver)


def _greedy_fill_solver(solver: Solver) -> list[int]:
    options = solver.add_options()
    if not options:
        return solver.current
    bits = {x: 1 << x for x in options}
    available = sum(bits.values())
    conflicts = {}
    for x in options:
        mask = 0
        for a in solver.A:
            mask |= completion_mask(a, x, solver.n)
        conflicts[x] = mask
    while options:
        # Union counts each blocked value once, exactly like the reference set.
        # Keep the original (damage, value) tie-break and Solver mutations.
        chosen = min(options, key=lambda x: ((conflicts[x] & available).bit_count(), x))
        solver.add(chosen)
        available &= ~(bits[chosen] | conflicts[chosen])
        options = [x for x in options if bits[x] & available]
        for x in options:
            conflicts[x] |= completion_mask(chosen, x, solver.n)
    return solver.current
