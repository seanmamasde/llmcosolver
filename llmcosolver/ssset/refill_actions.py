"""Expose a physically charged exact refill already proven by the ordinary one-fill width feature."""

from extremal.problems.salem_spencer.blocks import physical_path

from .block_search import LETTERS, Choice, candidate_menu
from .width_search import width


def _refills(root, state, ordinary, minimum_retained):
    by_state = {m.state for m in ordinary}
    options = []
    for m in ordinary:
        x = m.refill
        if len(m.state) != len(root) - 1 or x is None or x in state:
            continue
        if m.fit >= (width(state) if len(state) == len(root) else width(root)):
            continue
        # The intermediate removal/placement was already admissible under minimum_retained.
        # A new point absent in the parent guarantees two-leg cost == endpoint symmetric difference.
        end = tuple(sorted((*m.state, x)))
        if end in by_state or (
            minimum_retained and len(set(state) & set(end)) < minimum_retained
        ):
            continue
        total = m.cost + 1
        score = (
            8 * (width(root) - m.fit) / width(root) + 1.2 - 0.045 * total / len(root)
        )
        options.append(
            Choice(("restore", *m.token, x), end, total, m.hits, 0, m.fit, score)
        )
        by_state.add(end)
    return sorted(options, key=lambda m: (m.fit, m.cost, m.token))


def refill_menu(
    root, state, budget, *, primitive_only=False, minimum_retained=0, observer=None
):
    ordinary, stats, blocked = candidate_menu(
        root,
        state,
        budget,
        primitive_only=primitive_only,
        minimum_retained=minimum_retained,
        observer=observer,
    )
    if primitive_only:
        return ordinary, stats, blocked
    offers = _refills(root, state, ordinary, minimum_retained)
    reserve = offers[:3]
    if not reserve:
        return ordinary, stats, blocked
    kept = sorted(ordinary, key=lambda m: (-m.rank, m.cost, m.token))[
        : len(LETTERS) - len(reserve)
    ]
    stats.update(
        refill_compounds_considered=len(offers),
        refill_compounds_offered=len(reserve),
        refill_extra_ap_screens=0,
    )
    return sorted([*kept, *reserve], key=lambda m: m.token), stats, blocked


def refill_tape(root, state, budget):
    ordinary, _, _ = candidate_menu(root, state, budget)
    all_extra = _refills(root, state, ordinary, 0)
    final, _, _ = refill_menu(root, state, budget)
    offered = {m.token for m in final}
    candidates = []
    for m in ordinary:
        candidates.append(
            {
                "parent_action": m.token,
                "parent_child": m.state,
                "legal_fill_x": m.refill,
                "one_fill_width": m.fit,
                "ordinary_disposition": "offered"
                if m.token in offered
                else "replaced_by_compound",
            }
        )
    extra = []
    for m in all_extra:
        x = m.token[-1]
        mid = tuple(z for z in m.state if z != x)
        first = physical_path(state, mid)
        extra.append(
            {
                "token": m.token,
                "source": "cached exact one-fill mask",
                "intermediate": mid,
                "endpoint": m.state,
                "first_edits": first,
                "second_edit": ("add", x),
                "total_physical_cost": len(first) + 1,
                "offered": m.token in offered,
            }
        )
    return {
        "kind": "bounded exact one-fill reconstruction",
        "extra_ap_screens": 0,
        "original_menu": candidates,
        "all_compounds": extra,
    }
