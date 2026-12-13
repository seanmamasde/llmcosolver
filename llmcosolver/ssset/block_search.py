"""One budgeted width-repair tree with block translations, reflections and legal one-point edits."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

from extremal.problems.salem_spencer.blocks import (
    Block,
    cover_mixed,
    cross_hits,
    legal_insertions,
    members,
    physical_path,
)

from .width_search import LETTERS, checked, checksum, width


@dataclass(frozen=True)
class Budget:
    windows: int = 4
    offsets: int = 12
    cover_nodes: int = 10
    defect: int = 2
    expansions: int = 12
    branch: int = 3
    credits: int = 144
    depth: int = 7
    primitive_probes: int = 6

    def __post_init__(self):
        if (
            min(
                self.windows,
                self.offsets,
                self.expansions,
                self.branch,
                self.credits,
                self.depth,
                self.primitive_probes,
            )
            < 1
            or not 0 <= self.defect <= 3
            or self.cover_nodes < 0
        ):
            raise ValueError("invalid search limits")


@dataclass(frozen=True)
class Choice:
    token: tuple
    state: tuple
    cost: int
    hits: int
    opens: int
    fit: int
    rank: float
    refill: int | None = None


def windows(state, count):
    k = len(state)
    gaps = sorted(
        range(2, k - 1), key=lambda c: (-(state[c] - state[c - 1]), abs(2 * c - k), c)
    )
    return gaps[:count]


def offsets(gap, cap):
    if gap <= 1:
        return [0]
    if gap <= cap:
        return list(range(gap - 1, -1, -1))
    # Include one-step shifts as well as the full inward scan's endpoints.
    return sorted(
        set([0, 1] + [round((gap - 1) * i / max(1, cap - 3)) for i in range(cap - 2)]),
        reverse=True,
    )[:cap]


def _pair_refill(root, x):
    # An adjacent site inside the supplied envelope attains the exact two-point minimum.
    return x + 1 if x < root[-1] else x - 1


def removal_probes(root, state, budget):
    if len(root) - len(state) >= budget.defect:
        return []
    if len(root) == len(state) == 2 and width(state) > 2:
        # Keep the left point so two aggregate credits suffice for removal and refill.
        return [state[-1]]
    if len(state) <= 2:
        return []
    probes = [
        state[0],
        state[-1],
        *[v for c in windows(state, 2) for v in (state[c - 1], state[c])],
    ]
    return list(dict.fromkeys(probes[: budget.primitive_probes]))


def ranked_insertions(root, state):
    if len(root) == 2 and len(state) == 1:
        return [_pair_refill(root, state[0])]
    options = [x + root[0] for x in members(legal_insertions(state, root[0], root[-1]))]
    options.sort(
        key=lambda x: (
            max(state[-1], x) - min(state[0], x),
            x in root,
            abs(2 * x - state[0] - state[-1]),
            x,
        )
    )
    return options


def _feature_data(root, s):
    n = width(root)
    gap = len(root) - len(s)
    w = width(s)
    if gap <= 0:
        return 0, w, 8 * (n - w) / n + 1.2, None
    if len(root) == 2 and len(s) == 1:
        return 0, 2, 8 * (n - 2) / n - 0.65, _pair_refill(root, s[0])
    mask = legal_insertions(s, root[0], root[-1])
    lo = s[0] - root[0]
    hi = s[-1] - root[0]
    within = mask & ((1 << (hi + 1)) - 1) & ~((1 << lo) - 1)
    op = within.bit_count()
    refill = None
    if op:
        fit = w
        refill = root[0] + (within & -within).bit_length() - 1
    else:
        lower = mask & ((1 << lo) - 1)
        upper = mask >> (hi + 1)
        extensions = []
        if lower:
            x = lower.bit_length() - 1
            extensions.append((lo - x, root[0] + x))
        if upper:
            distance = (upper & -upper).bit_length()
            extensions.append((distance, root[0] + hi + distance))
        fit = n + 1
        if extensions:
            distance, refill = min(extensions)
            fit = w + distance
    score = 8 * (n - fit) / n + 0.35 * math.log1p(min(20, op)) - 0.65 * gap
    return op, fit, score, refill


def features(root, s):
    return _feature_data(root, s)[:3]


def candidate_menu(
    root, state, b, *, primitive_only=False, minimum_retained=0, observer=None
):
    n = width(root)
    k = len(root)
    gap = k - len(state)
    raw = {}
    stats = Counter()
    blocked = None

    current = set(state)

    def offer(tok, s, hits=0, partition=None):
        s = tuple(s)
        if not s or s == state or len(s) > k or k - len(s) > b.defect:
            return
        cost = len(current ^ set(s))
        if observer is not None:
            observer(tok, s, partition)
        # Hereditary replay removes all old-only points before adding new-only points.
        if minimum_retained and (len(state) + len(s) - cost) // 2 < minimum_retained:
            stats["below_replay_floor"] += 1
            return
        if cost == 0:
            return
        rank = 8 * (n - width(s)) / n - 0.63 * (k - len(s)) - 0.04 * cost / k
        if s not in raw or (rank, tok) > (raw[s][0], raw[s][1]):
            raw[s] = (rank, tok, cost, hits)

    if not primitive_only:
        for cut in windows(state, b.windows):
            x, y = state[:cut], state[cut:]
            a0 = Block.make(x)
            b0 = Block.make(y)
            dist = y[0] - x[-1]
            start0 = y[0] - x[0]
            stats["cut_windows"] += 1
            for side, flip in ((int(len(y) <= len(x)), False), (0, True), (1, True)):
                a = a0.reflect() if flip and side == 0 else a0
                z = b0.reflect() if flip and side == 1 else b0
                for dx in offsets(dist, b.offsets):
                    if dx == 0 and not flip:
                        continue
                    t = start0 - dx
                    stats["placements_screened"] += 1
                    hits = cross_hits(a, z, t)
                    h = hits[0].bit_count() + hits[1].bit_count()
                    tok = ("seat", cut, side, int(flip), dx)
                    if h:
                        stats["blocked_placements"] += 1
                        if blocked is None:
                            blocked = {
                                "action": tok,
                                "outer_conflict_sites": h,
                                "first_left": next(members(hits[0]), None),
                                "first_right": next(members(hits[1]), None),
                            }
                    if h > 6 or (h and (b.defect <= gap or not b.cover_nodes)):
                        stats["screen_pruned"] += 1
                        continue
                    deleted, nodes = cover_mixed(
                        a, z, t, hits, limit=b.defect - gap, nodes=b.cover_nodes
                    )
                    stats["cover_nodes"] += nodes
                    if deleted is None:
                        stats["no_cover_within_cap"] += 1
                        continue
                    off = x[0] + (dx if side == 0 else 0)
                    exclude = set(deleted)
                    s = tuple(v + off for v in a.values if v not in exclude) + tuple(
                        v + t + off for v in z.values if v + t not in exclude
                    )
                    partition = (
                        len(a.values) - sum(v <= a.span for v in deleted)
                        if observer is not None
                        else None
                    )
                    offer(tok, s, h, partition)
                    stats["feasible_layouts"] += 1
                    stats["defect_layouts"] += bool(deleted)
    layouts = sorted(raw.items(), key=lambda v: (-v[1][0], v[1][2], v[1][1]))
    # Keep distinct rigid/defect alternatives and cheap translations before expensive refill probes.
    selected = []
    for group, cap in [
        (layouts, 4),
        ([v for v in layouts if len(v[0]) == len(state)], 3),
        ([v for v in layouts if len(v[0]) < len(state)], 3),
        (sorted(layouts, key=lambda v: (v[1][2], -v[1][0])), 2),
    ]:
        for v in group[:cap]:
            if v not in selected:
                selected.append(v)
    raw = dict(selected)
    macro_count = len(raw)
    if gap > 0:
        opts = ranked_insertions(root, state)
        stats["legal_adds"] = n - 1 if k == 2 else len(opts)
        for x in opts[: b.primitive_probes]:
            offer(("add", x), sorted((*state, x)))
    for x in removal_probes(root, state, b):
        offer(("remove", x), [v for v in state if v != x])
        stats["remove_probes"] += 1
    ms = []
    for s, (_, tok, c, h) in raw.items():
        op, fit, q, refill = _feature_data(root, s)
        ms.append(Choice(tok, s, c, h, op, fit, q - 0.045 * c / k, refill))
        stats["feature_probes"] += 1
    ms.sort(key=lambda m: (-m.rank, m.cost, m.token))
    pr = [m for m in ms if m.token[0] != "seat"]
    seats = [m for m in ms if m.token[0] == "seat"]
    chosen = []
    for group, cap in [
        (seats, 7),
        (pr, 4),
        ([m for m in seats if m.hits], 2),
        ([m for m in pr if m.token[0] == "add"], 2),
        (ms, len(ms)),
    ]:
        for m in group[:cap]:
            if m not in chosen and len(chosen) < len(LETTERS):
                chosen.append(m)
    stats["retained_blocks"] = sum(m.token[0] == "seat" for m in chosen)
    stats["shortlisted_layouts"] = macro_count
    return sorted(chosen, key=lambda m: m.token), dict(stats), blocked


def prompt(root, state, menu, left):
    def view(s):
        if len(s) <= 48:
            return ",".join(map(str, s))
        gaps = sorted(((s[i] - s[i - 1], i) for i in range(1, len(s))), reverse=True)[
            :8
        ]
        return f"{list(s[:8])} ... {list(s[-8:])} largest (gap,cut)={gaps}"

    lines = [
        "Shorten the inclusive width of this AP-free set. Return exactly k points. Choose a legal repair by its letter. Seat moves shift one side at a cut; side 0 is left, 1 right. A reflection reverses that block. Repair a deficit with later edits.",
        f"k={len(root)} initial_width={width(root)} current_size={len(state)} width={width(state)} primitive_credits={left}",
        f"input={view(root)}",
        f"now={view(state)}",
        "letter edit(cut,side,reflect,inward) cost width deficit crossed_sites interior_adds one_fill_width",
    ]
    if any(m.token[0] == "edge_rebuild" for m in menu):
        lines.insert(
            -1,
            "EDGE_REBUILD removes the first two listed coordinates and inserts the last two in order. All four physical edits are legal and charged.",
        )
    if any(m.token[0] == "restore" for m in menu):
        lines.insert(
            -1,
            "RESTORE applies the following remove or seat edit, then inserts the final coordinate. Cost charges both edits and all displaced points.",
        )
    lines.extend(
        f"{ch} {' '.join(map(str, m.token))} {m.cost} {width(m.state)} {len(root) - len(m.state)} {m.hits} {m.opens} {m.fit}"
        for ch, m in zip(LETTERS, menu)
    )
    return "\n".join(lines)


def tree(
    case,
    budget,
    *,
    primitive_only=False,
    weight=0.7,
    minimum_retained=0,
    clock=None,
    closure_guided=False,
    menu_fn=candidate_menu,
):
    menu_protocol = None
    if closure_guided in ("reconstruct", "reconstruct_model"):
        from .refill_actions import refill_menu

        menu_fn = refill_menu
        menu_protocol = "exact-refill-v1"
    elif closure_guided == "edge_rebuild":
        from .edge_reconstruction import edge_menu

        menu_fn = edge_menu
        menu_protocol = "edge-rebuild-v1"
    elif not isinstance(closure_guided, bool):
        raise ValueError("unknown closure selection mode")
    apply_closure_priority = (
        bool(closure_guided) and closure_guided != "reconstruct_model"
    )
    root = checked(case["root"])
    b = budget
    best = root
    path = ()
    best_path = ()
    credit = 0
    tot = Counter()
    history = []
    discover = []
    front = [(0.0, root, (), frozenset([root]))]
    visited = set()
    nodes = 0
    while front and nodes < b.expansions and credit < b.credits:
        front.sort(key=lambda v: (-v[0], len(v[2]), v[1]))
        priority, s, path, anc = front.pop(0)
        if s in visited or len(path) >= b.depth:
            continue
        visited.add(s)
        moves, stats, block = menu_fn(
            root, s, b, primitive_only=primitive_only, minimum_retained=minimum_retained
        )
        tot.update(stats)
        left = b.credits - credit
        if not moves:
            continue
        scores = yield root, s, moves, left
        geom = [m.rank for m in moves]

        def std(v):
            mean = sum(v) / len(v)
            dev = max(0.2, (sum((i - mean) ** 2 for i in v) / len(v)) ** 0.5)
            return [(x - mean) / dev for x in v]

        if scores is not None and (
            len(scores) != len(moves) or not all(math.isfinite(x) for x in scores)
        ):
            raise ValueError("invalid policy logits")
        ranks = (
            geom
            if scores is None
            else [
                weight * x + (1 - weight) * y
                for x, y in zip(std(scores), std(geom), strict=True)
            ]
        )
        if apply_closure_priority:
            from .closure_selection import closure_priorities

            original_ranks = ranks
            ranks, origins = closure_priorities(
                root, s, best, moves, original_ranks, priority
            )
        event = {
            "state": s,
            "parent_actions": [p[0] for p in path],
            "credit_before": credit,
            "menu": [
                {
                    "token": m.token,
                    "cost": m.cost,
                    "w": width(m.state),
                    "gap": len(root) - len(m.state),
                    "h": m.hits,
                    "fit": m.fit,
                    "opens": m.opens,
                    "geom": m.rank,
                }
                for m in moves
            ],
            "logits": scores,
            "solver": stats,
            "first_blocked": block,
            "edges": [],
        }
        if apply_closure_priority:
            event.update(
                selection_scores=ranks,
                original_scores=original_ranks,
                score_origins=origins,
                incumbent_width=width(best),
                parent_priority=priority,
                selection_rule="closure-continuation-v3",
            )
        taken = 0
        for i in sorted(range(len(moves)), key=lambda i: (-ranks[i], moves[i].cost, i)):
            m = moves[i]
            if m.state in anc or m.state in visited:
                continue
            if credit + m.cost > b.credits:
                tot["too_expensive"] += 1
                continue
            credit += m.cost
            newpath = path + ((m.token, m.state),)
            edge = {"i": i, "end_credit": credit, "state": m.state}
            if clock is not None:
                edge["observed_ns"] = clock()
            event["edges"].append(edge)
            taken += 1
            if len(m.state) == len(root) and width(m.state) < width(best):
                best = m.state
                best_path = newpath
                discover.append(
                    {
                        "credit": credit,
                        "width": width(best),
                        "coordinates": best,
                        "path": [t for t, _ in best_path],
                    }
                )
            # Cumulative local policy preference, with physically feasible closure, controls the next expansion.
            newpriority = (
                0.25 * priority + 0.65 * m.rank + 0.35 * ranks[i] - 0.18 * len(newpath)
            )
            front.append((newpriority, m.state, newpath, anc | {m.state}))
            if taken == b.branch:
                break
        history.append(event)
        nodes += 1
    prev = root
    steps = []
    for t, end in best_path:
        ops = physical_path(prev, end)
        steps.append({"action": t, "edits": ops, "state": end})
        prev = end
    return {
        **({"menu_protocol": menu_protocol} if menu_protocol else {}),
        "id": case["id"],
        "family": case["family"],
        "root": root,
        "k": len(root),
        "initial": width(root),
        "width": width(best),
        "gain": width(root) - width(best),
        "best": best,
        "sha256": checksum(best),
        "primitive_credits": credit,
        "expansions": nodes,
        "cap": asdict(b),
        "solver": dict(tot),
        "first_blocked": next(
            (e["first_blocked"] for e in history if e["first_blocked"]), None
        ),
        "discoveries": discover,
        "path": steps,
        "trace": history,
    }


def solve(
    cases,
    budget,
    scorer=None,
    *,
    primitive_only=False,
    closure_guided=False,
    clock=None,
    menu_fn=candidate_menu,
):
    active = [
        (
            i,
            tree(
                c,
                budget,
                primitive_only=primitive_only,
                closure_guided=closure_guided,
                clock=clock,
                menu_fn=menu_fn,
            ),
            None,
        )
        for i, c in enumerate(cases)
    ]
    rows = [None] * len(cases)
    while active:
        pending = []
        for i, t, previous in active:
            try:
                r = t.send(previous)
            except StopIteration as e:
                rows[i] = e.value
            else:
                pending.append((i, t, r))
        scores = (
            scorer([r for _, _, r in pending])
            if pending and scorer
            else [None] * len(pending)
        )
        active = [(i, t, v) for (i, t, _), v in zip(pending, scores, strict=True)]
    return rows
