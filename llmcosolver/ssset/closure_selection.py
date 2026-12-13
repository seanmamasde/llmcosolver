"""Priority for an already verified exact-k terminal or an exactly refillable one-short prefix."""

import math

from .width_search import width


def closure_priorities(root, state, incumbent, moves, ordinary, priority=0.0):
    """Reserve a continuation only when the next edit or one legal refill beats the incumbent.

    Carry the incoming priority only for verified improving continuations. A bounded
    policy tie-break differentiates alternatives in the same geometry tier. The
    caller's path and aggregate edit limits bound the search depth.
    """
    k = len(root)
    limit = width(incumbent)
    decorated = []
    for i, move in enumerate(moves):
        gap = k - len(move.state)
        if gap in (0, 1) and move.fit < limit:
            decorated.append((int(gap == 0), -move.fit, -move.cost, i))
    if not decorated:
        return list(ordinary), ["policy"] * len(moves)
    qualities = sorted({key[:3] for key in decorated})
    score = list(ordinary)
    origin = ["policy"] * len(moves)
    for done, attainable, cost, i in decorated:
        tier = qualities.index((done, attainable, cost))
        gain = limit - moves[i].fit
        score[i] = (
            8.0
            + 12.0 * math.log1p(gain)
            + 4.0 * max(0.0, priority)
            + 2.0 * tier
            + 0.45 * max(-1.0, min(1.0, ordinary[i]))
        )
        origin[i] = "exact_k_improvement" if done else "one_legal_refill"
    return score, origin
