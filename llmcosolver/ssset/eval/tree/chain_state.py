"""Deterministic seed scheduling for sequential evaluation."""

import random


def seed_order(set_count, seed, n):
    if set_count <= 0:
        raise ValueError(f"set_count must be positive, got {set_count}")
    order = list(range(set_count))
    random.Random(f"chain:{seed}:{n}").shuffle(order)
    return tuple(order)


def seeds_for_trees(seed_sets, order, first_tree, count):
    return [seed_sets[order[(first_tree + i) % len(order)]] for i in range(count)]
