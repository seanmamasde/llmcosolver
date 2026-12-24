"""Differential checks for exact greedy choices and candidate features."""

import itertools
import random
import unittest
from unittest.mock import patch

from llmcosolver.ssset.domain import solver as module
from llmcosolver.ssset.domain.prompt import build_messages, full_remove_menu
from llmcosolver.ssset.domain.solver import Solver


def reference_fill(solver):
    while options := solver.add_options():
        addable = set(options)
        chosen = min(
            options,
            key=lambda x: (len(solver._affected_addable_values(x, addable)), x),
        )
        solver.add(chosen)
    return solver.current


class RecordingSolver(Solver):
    def __init__(self, n, initial=()):
        self.added = []
        super().__init__(n, initial)
        self.added.clear()

    def add(self, value):
        super().add(value)
        self.added.append(value)


class GreedyEquivalenceTests(unittest.TestCase):
    def check_completion(self, n, current):
        old = RecordingSolver(n, current)
        new = RecordingSolver(n, current)
        self.assertEqual(module._greedy_fill_solver(new), reference_fill(old))
        self.assertEqual(new.added, old.added)
        self.assertEqual(new.bad, old.bad)
        self.assertEqual(new.add_options(), old.add_options())

    def test_every_feasible_small_set(self):
        for n in range(1, 11):
            for bits in itertools.product((False, True), repeat=n):
                current = [x + 1 for x, keep in enumerate(bits) if keep]
                try:
                    Solver(n, current)
                except ValueError:
                    continue
                with self.subTest(n=n, current=current):
                    self.check_completion(n, current)

    def test_random_partial_states_and_removals(self):
        rng = random.Random(331)
        for n in (27, 69, 115, 331):
            for _ in range(12):
                state = Solver(n)
                for _ in range(rng.randrange(1, 30)):
                    options = state.add_options()
                    if not options:
                        break
                    state.add(rng.choice(options))
                for x in rng.sample(state.current, len(state.current) // 3):
                    state.remove(x)
                self.check_completion(n, state.current)

    def test_features_prompts_and_input_state(self):
        for current in ([], [1], [1, 4, 10, 12], [1, 2, 4, 8, 9]):
            state = Solver(27, current)
            before = (state.current, list(state.bad))
            with full_remove_menu():
                actual = (state.add_candidate_features(), state.remove_candidate_features(), build_messages(state, 80))
                with patch.object(module, "_greedy_fill_solver", reference_fill):
                    expected = (state.add_candidate_features(), state.remove_candidate_features(), build_messages(state, 80))
            self.assertEqual(actual, expected)
            self.assertEqual((state.current, state.bad), before)


if __name__ == "__main__":
    unittest.main()
