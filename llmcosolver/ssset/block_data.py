"""Fresh construction families, sealed headroom certificates and replay-checked block teachers."""

import math
import random

from extremal.problems.salem_spencer.blocks import (
    legal_insertions,
    members,
    physical_path,
)
from extremal.problems.salem_spencer.state import IncrementalSet

from .block_search import Budget, candidate_menu, prompt
from .domain.sizes import get_optimal_size
from .width_search import checked, checksum, width

FAMILIES = {
    "train": ("coprime_bands", "weighted_gap_witness"),
    "selection": ("ternary_anchor_fill",),
    "test": ("modular_square_shell", "balanced_halves_fill"),
}
SEEDS = {"train": 31000001, "selection": 43000013, "test": 56000017}
PROTECTED = {*range(567, 571), 585, 586, *range(608, 615)}


def shape(s):
    s = sorted(s)
    z = [x - s[0] for x in s]
    g = math.gcd(*z) or 1
    t = tuple(x // g for x in z)
    return checksum(min(t, tuple(t[-1] - x for x in reversed(t))))


def physical_states(s, t):
    cur = set(s)
    yield tuple(sorted(cur))
    for op, x in physical_path(s, t):
        if op == "remove":
            cur.remove(x)
        else:
            cur.add(x)
        yield tuple(sorted(cur))


def instance(family, seed):
    rng = random.Random(seed)
    training = family in FAMILIES["train"]
    n = rng.choice(
        [36, 43, 49, 57, 67, 74] if training else [53, 61, 71, 79, 91, 101, 111]
    )
    if family in ("cubic_quotient_fill", "recursive_bisection_fill"):
        n = rng.choice([111, 125, 139, 151, 165])
    base = IncrementalSet(n)
    order = list(range(1, n + 1))
    rng.shuffle(order)
    if family == "coprime_bands":
        m = rng.choice((6, 10, 14))
        u = rng.randrange(m)
        order.sort(key=lambda x: math.gcd(x + u, m))
    elif family == "weighted_gap_witness":
        while opts := base.add_options():
            bag = rng.sample(opts, min(5, len(opts)))
            base.add(
                max(
                    bag,
                    key=lambda x: (
                        min((abs(x - y) for y in base.current), default=n)
                        * rng.uniform(0.5, 1.5)
                    ),
                )
            )
    elif family == "ternary_anchor_fill":
        seeds = [x for x in order if "2" not in _digits(x - 1, 3)]
        rng.shuffle(seeds)
        for x in seeds[: len(seeds) * 2 // 3]:
            if base.is_addable(x):
                base.add(x)
    elif family == "modular_square_shell":
        m = rng.choice((17, 29, 37))
        a = rng.randrange(m)
        b = rng.randrange(1, m)
        center = rng.randrange(m)
        order.sort(key=lambda x: ((a + b * x) ** 2 - center) % m)
    elif family == "cubic_quotient_fill":
        p = rng.choice((13, 19, 31, 37))
        offset = rng.randrange(p)
        order.sort(key=lambda x: pow(x + offset, 3, p))
    elif family == "recursive_bisection_fill":
        # Visit one point from each half before subdividing either interval again.
        intervals = [(1, n)]
        order = []
        while intervals:
            lo, hi = intervals.pop(0)
            mid = rng.randint((2 * lo + hi) // 3, (lo + 2 * hi + 2) // 3)
            order.append(mid)
            children = [(a, b) for a, b in ((lo, mid - 1), (mid + 1, hi)) if a <= b]
            rng.shuffle(children)
            intervals.extend(children)
    elif family == "bit_reverse_fill":
        salt = rng.randrange(1, 2 ** n.bit_length())
        order.sort(key=lambda x: int(f"{x ^ salt:0{n.bit_length()}b}"[::-1], 2))
    elif family == "circular_arc_fill":
        m = rng.choice((11, 17, 23, 31))
        ph = rng.randrange(m)
        unit = rng.randrange(1, m)
        order.sort(key=lambda x: abs((unit * x + ph) % m - m // 2))
    elif family == "even_shell_fill":
        ph = rng.randrange(n)
        order.sort(key=lambda x: (x ^ ph).bit_count())
    elif family == "balanced_halves_fill":
        for x in order:
            y = n + 1 - x
            if x == y or not base.is_addable(x):
                continue
            base.add(x)
            if base.is_addable(y):
                base.add(y)
            else:
                base.remove(x)
    else:
        raise ValueError(family)
    for x in order:
        if base.is_addable(x):
            base.add(x)
    compact = tuple(base.current)
    k = len(compact)
    if k < 9 or k in PROTECTED:
        return None
    cuts = list(range(3, k - 2))
    cuts.sort(key=lambda c: -(compact[c] - compact[c - 1]))
    cuts = cuts[:4]
    rng.shuffle(cuts)
    shifts = list(range(1, min(29, n // 3) + 1))
    rng.shuffle(shifts)
    ys = None
    for c in cuts:
        for dx in shifts:
            if dx < 2:
                continue
            temp = compact[:c] + tuple(x + dx for x in compact[c:])
            try:
                ys = checked(temp)
                break
            except ValueError:
                continue
        if ys is not None:
            break
    if ys is None:
        return None
    root = ys
    if seed % 3:
        # Jam the relocated interface without leaking the planted compact coordinates to the search.
        for idx in rng.sample(range(1, k - 1), k - 2):
            s = ys[:idx] + ys[idx + 1 :]
            possible = [
                x + ys[0]
                for x in members(legal_insertions(s, ys[0], ys[-1]))
                if x + ys[0] not in ys
            ]
            if possible:
                root = tuple(sorted((*s, rng.choice(possible))))
                break
    exact = get_optimal_size(width(root))
    slack = (exact - k) if exact else None
    if not training and (slack is None or slack > 6):
        return None
    cert = [root] + ([ys] if root != ys else []) + [compact]
    assert all(checked(s) == s for s in cert) and width(compact) < width(root)
    case = {"id": f"{family}-{seed}", "family": family, "seed": seed, "root": root}
    evidence = {
        "id": case["id"],
        "compact": compact,
        "precorruption": ys,
        "cut": c,
        "displacement": dx,
        "root_width": width(root),
        "headroom": width(root) - width(compact),
        "k": k,
        "exact_deficit_at_root_width": slack,
        "density": k / width(root),
        "certificate": cert,
    }
    return case, evidence


def _digits(n, b):
    s = ""
    while n:
        s += str(n % b)
        n //= b
    return s


def expert(case, evidence, budget=None):
    budget = Budget() if budget is None else budget
    root = tuple(case["root"])
    reference = evidence["compact"]
    mode = case["seed"] % 3
    front = [(root, [], (), 0)]
    best = None
    for depth in range(4):
        nxt = []
        seen = set()
        for s, turns, hist, cost in front:
            moves, _, _ = candidate_menu(root, s, budget)
            left = budget.credits - cost
            if not moves:
                continue
            text = prompt(root, s, moves, left)
            for j, m in enumerate(moves):
                if m.state in hist or m.state == root or m.cost > left:
                    continue
                if depth == 0 and m.token[0] != "seat":
                    continue
                path = turns + [
                    {
                        "prompt": text,
                        "label": j,
                        "count": len(moves),
                        "token": m.token,
                        "pre": s,
                        "post": m.state,
                        "edits": physical_path(s, m.state),
                        "left": left,
                    }
                ]
                kinds = [r["token"][0] for r in path]
                typed = "add" in kinds or "remove" in kinds
                three = typed and len(path) >= 3
                if (
                    len(m.state) == len(root)
                    and width(m.state) < width(root)
                    and any(x == "seat" for x in kinds)
                ):
                    # Each accepted continuation strictly improves every earlier restored prefix.
                    previous = [
                        width(r["post"]) for r in turns if len(r["post"]) == len(root)
                    ]
                    if not previous or width(m.state) < min(previous):
                        key = (
                            int(three if mode == 2 else typed if mode == 1 else True),
                            width(root) - width(m.state),
                            -cost - m.cost,
                            -len(path),
                        )
                        if best is None or key > best[0]:
                            best = key, path
                if m.state in seen:
                    continue
                seen.add(m.state)
                dist = min(
                    len(set(m.state) ^ {x + y for x in reference})
                    for y in (0, m.state[0] - reference[0], m.state[-1] - reference[-1])
                )
                rank = (
                    3 * (m.hits > 0 and not turns and mode > 0)
                    + m.rank
                    - 0.04 * dist
                    + 0.15 * typed
                )
                nxt.append((rank, m.state, path, hist + (s,), cost + m.cost))
        nxt.sort(key=lambda x: (-x[0], x[1]))
        front = [r[1:] for r in nxt[:3]]
    if best is None:
        return None
    turns = best[1]
    last = turns[-1]["post"]
    return dict(
        **case,
        turns=turns,
        k=len(root),
        initial_width=width(root),
        terminal_width=width(last),
        gain=width(root) - width(last),
        terminal=last,
        has_primitive=any(t["token"][0] != "seat" for t in turns),
        privileged_compact=evidence["compact"],
        source_orbit=shape(root),
    )
