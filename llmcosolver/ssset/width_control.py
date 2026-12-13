"""A closure-first, width-specific deterministic policy for the common physical-action tree."""

from .width_search import width


def closure_scores(requests):
    all_scores = []
    for root, state, moves, _ in requests:
        n = width(root)
        gap = len(root) - len(state)
        old = set(root)
        # Score the known legal completion first at k-1. On plateaus, keep removals
        # that expose an interior option and avoid favoring the reverse of an edit.
        scores = []
        for m in moves:
            newborn = len(set(state) - old)
            quality = (n - m.fit) / n
            if m.op == "add":
                if gap == 1:
                    score = 8 * (m.width < n) + 7 * quality + 0.5 * (m.x not in old)
                else:
                    score = (
                        2 * (m.fit < n)
                        + 5 * quality
                        + 0.2 * min(m.opens, 5)
                        + 0.3 * (m.x not in old)
                    )
            else:
                score = (
                    3 * (gap == 0 and m.fit < n)
                    + 4 * quality
                    + 1.5 * (n - m.width) / n
                    + 0.22 * min(m.opens, 6)
                    - 0.45 * gap
                )
                if gap and m.x not in old and newborn:
                    score -= 0.8
            scores.append(score)
        all_scores.append(scores)
    return all_scores
