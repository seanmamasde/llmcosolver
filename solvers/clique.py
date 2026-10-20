"""Bitset branch-and-bound with valid coloring bounds and all-optimum enumeration."""

import time


class Stopped(Exception):
    pass


class CliqueSolver:
    def __init__(self, adjacency, *, seconds=0, max_nodes=0):
        self.adjacency = adjacency
        self.deadline = time.monotonic() + seconds if seconds else float("inf")
        self.max_nodes = max_nodes
        self.nodes = 0
        self.best = []

    def check(self):
        self.nodes += 1
        if time.monotonic() >= self.deadline:
            raise Stopped("time_limit")
        if self.max_nodes and self.nodes > self.max_nodes:
            raise Stopped("node_limit")

    def color_sort(self, candidates):
        order, bounds, color = [], [], 0
        while candidates:
            color += 1
            available = candidates
            while available:
                bit = available & -available
                vertex = bit.bit_length() - 1
                candidates ^= bit
                available ^= bit
                available &= ~self.adjacency[vertex]
                order.append(vertex)
                bounds.append(color)
        return order, bounds

    def maximum(self, warm=()):
        self.best = list(warm)
        for i, v in enumerate(warm):
            if any(not (self.adjacency[v] >> w & 1) for w in warm[:i]):
                raise ValueError("warm start is not a clique")

        def visit(selected, candidates):
            self.check()
            order, bounds = self.color_sort(candidates)
            for vertex, bound in zip(reversed(order), reversed(bounds)):
                if len(selected) + bound <= len(self.best):
                    return
                extended = selected + [vertex]
                remaining = candidates & self.adjacency[vertex]
                if remaining:
                    visit(extended, remaining)
                elif len(extended) > len(self.best):
                    self.best = extended
                candidates &= ~(1 << vertex)

        visit([], (1 << len(self.adjacency)) - 1)
        return sorted(self.best)

    def enumerate(self, size):
        def visit(selected, candidates):
            self.check()
            if len(selected) == size:
                yield sorted(selected)
                return
            order, bounds = self.color_sort(candidates)
            for vertex, bound in zip(reversed(order), reversed(bounds)):
                # Equality must remain searchable to retain every optimal clique.
                if len(selected) + bound < size:
                    return
                yield from visit(
                    selected + [vertex], candidates & self.adjacency[vertex]
                )
                candidates &= ~(1 << vertex)

        yield from visit([], (1 << len(self.adjacency)) - 1)
