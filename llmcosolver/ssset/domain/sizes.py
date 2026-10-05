"""Historical finite-table interface backed by the mathematical reference."""

from extremal.problems.salem_spencer.reference import reference

MAX_KNOWN_N = 211
SZ_TABLE = {n: reference(n).optimal for n in range(MAX_KNOWN_N + 1)}


def get_optimal_size(n):
    return SZ_TABLE.get(int(n))


def is_frontier(n):
    current, previous = SZ_TABLE.get(int(n)), SZ_TABLE.get(int(n) - 1)
    return current is not None and previous is not None and current > previous
