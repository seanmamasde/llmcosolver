"""Root-only optional end reconstruction. All unlatching and refill edits are explicit and charged."""

from extremal.problems.salem_spencer.blocks import (
    legal_insertions,
    members,
    physical_path,
)

from .block_search import Choice, windows
from .refill_actions import refill_menu, refill_tape
from .width_search import LETTERS, width


def _edge_options(root, state, config, minimum_retained):
    stats = {"edge_pairs": 0, "edge_refill_probes": 0, "edge_legal_completions": 0}
    if len(state) != len(root) or len(state) < 5:
        return [], stats, []
    chosen = {}
    details = []
    floor = state[0]
    ceil = state[-1]
    base = width(state)
    separators = windows(state, 2)
    groups = [(state[0], state[-1]), (state[0], state[1]), (state[-2], state[-1])]
    groups.extend(
        (end, x)
        for j in separators
        for end in (state[0], state[-1])
        for x in (state[j - 1], state[j])
        if end != x
    )
    for drop in dict.fromkeys(tuple(sorted(pair)) for pair in groups):
        remain = tuple(x for x in state if x not in drop)
        if len(remain) < minimum_retained:
            continue
        stats["edge_pairs"] += 1
        mask = legal_insertions(remain, floor, ceil)
        for x in drop:
            mask &= ~(1 << (x - floor))
        options = [floor + x for x in members(mask)]
        options.sort(key=lambda x: (max(remain[-1], x) - min(remain[0], x), x))
        record = {
            "drop": drop,
            "kept": remain,
            "all_first": options,
            "first_probe_cap": config.primitive_probes,
            "second_probes": [],
        }
        details.append(record)
        for x in options[: config.primitive_probes]:
            mid = tuple(sorted((*remain, x)))
            nextmask = legal_insertions(mid, floor, ceil)
            stats["edge_refill_probes"] += 1
            for y in drop:
                nextmask &= ~(1 << (y - floor))
            second = sorted(
                (floor + p for p in members(nextmask)),
                key=lambda z: (max(mid[-1], z) - min(mid[0], z), z),
            )
            rec = {"add": x, "all_second": second, "best_width": None}
            record["second_probes"].append(rec)
            if not second:
                continue
            y = second[0]
            new = tuple(sorted((*mid, y)))
            n = width(new)
            rec["best_width"] = n
            stats["edge_legal_completions"] += 1
            if n >= base:
                continue
            tok = ("edge_rebuild", *drop, x, y)
            score = 8 * (width(root) - n) / width(root) + 1.2 - 0.045 * 4 / len(root)
            move = Choice(tok, new, 4, 0, 0, n, score)
            if new not in chosen or tok < chosen[new].token:
                chosen[new] = move
    return (
        sorted(chosen.values(), key=lambda m: (m.fit, m.cost, m.token)),
        stats,
        details,
    )


def edge_menu(
    root, state, budget, *, primitive_only=False, minimum_retained=0, observer=None
):
    base, stats, blocked = refill_menu(
        root,
        state,
        budget,
        primitive_only=primitive_only,
        minimum_retained=minimum_retained,
        observer=observer,
    )
    if primitive_only:
        return base, stats, blocked
    found, counts, _ = _edge_options(root, state, budget, minimum_retained)
    stats.update(counts)
    # Count unsuccessful probes as well, including every examined first-insertion prefix.
    stats["feature_probes"] = (
        stats.get("feature_probes", 0)
        + counts["edge_pairs"]
        + counts["edge_refill_probes"]
    )
    if not found:
        return base, stats, blocked
    extra = found[:2]
    stats["edge_compounds_offered"] = len(extra)
    keep = sorted(base, key=lambda m: (-m.rank, m.cost, m.token))[
        : len(LETTERS) - len(extra)
    ]
    return sorted([*keep, *extra], key=lambda m: m.token), stats, blocked


def edge_tape(root, state, budget):
    base = refill_tape(root, state, budget)
    extra, counts, details = _edge_options(root, state, budget, 0)
    final, _, _ = edge_menu(root, state, budget)
    offered = {m.token for m in final}
    base.update(
        edge_pairs=details,
        edge_work=counts,
        edge_candidates=[
            {
                "token": m.token,
                "endpoint": m.state,
                "edits": physical_path(state, m.state),
                "offered": m.token in offered,
            }
            for m in extra
        ],
    )
    return base
