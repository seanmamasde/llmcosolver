"""Non-tree greedy displacement/closure walk from exactly the supplied coordinates."""

from collections import Counter
from dataclasses import asdict

from extremal.problems.salem_spencer.blocks import physical_path

from .block_search import candidate_menu
from .width_search import checked, checksum, width


def displacement_walk(case, budget, menu_fn=candidate_menu, *, path_edits=None):
    path_cap = budget.credits if path_edits is None else path_edits
    if type(path_cap) is not int or path_cap < 1:
        raise ValueError("positive path edit budget required")
    path_cost = 0
    root = checked(case["root"])
    state = root
    k = len(root)
    best = root
    path = []
    best_path = []
    spent = 0
    visited = set()
    events = []
    hits = []
    stats = Counter()
    for _ in range(budget.expansions):
        if spent >= budget.credits:
            break
        visited.add(state)
        moves, counts, first = menu_fn(root, state, budget)
        stats.update(counts)
        if not moves:
            break
        # Evaluate the predicted achievable one-fill width first and then favor immediately realized width.
        scores = [
            (
                len(m.state) == k and m.fit < width(best),
                m.fit < width(best),
                -m.fit,
                m.opens > 0,
                m.rank,
                -m.cost,
            )
            for m in moves
        ]
        order = sorted(range(len(moves)), key=lambda i: scores[i], reverse=True)
        e = {
            "state": state,
            "parent_actions": [x[0] for x in path],
            "credit_before": spent,
            "path_remaining": path_cap - path_cost,
            "menu": [
                {
                    "token": m.token,
                    "cost": m.cost,
                    "w": width(m.state),
                    "gap": k - len(m.state),
                    "h": m.hits,
                    "fit": m.fit,
                    "opens": m.opens,
                    "geom": m.rank,
                }
                for m in moves
            ],
            "logits": None,
            "control_priorities": scores,
            "solver": counts,
            "first_blocked": first,
            "edges": [],
        }
        next_step = None
        for i in order:
            m = moves[i]
            s = m.state
            if (
                s in visited
                or spent + m.cost > budget.credits
                or path_cost + m.cost > path_cap
            ):
                continue
            spent += m.cost
            e["edges"].append({"i": i, "end_credit": spent, "state": s})
            new_path = path + [(m.token, s)]
            if len(s) == k and width(s) < width(best):
                best = s
                best_path = new_path
                hits.append(
                    {
                        "credit": spent,
                        "width": width(s),
                        "coordinates": s,
                        "path": [a for a, _ in new_path],
                    }
                )
            if next_step is None:
                next_step = (s, new_path, path_cost + m.cost)
            if len(e["edges"]) == budget.branch:
                break
        events.append(e)
        if next_step is None:
            break
        state, path, path_cost = next_step
        if len(path) >= budget.depth or path_cost == path_cap:
            break
    steps = []
    old = root
    for token, s in best_path:
        steps.append({"action": token, "state": s, "edits": physical_path(old, s)})
        old = s
    return {
        "id": case["id"],
        "family": case.get("family", "supplied"),
        "method": "deterministic displacement and one-fill greedy walk",
        "root": root,
        "k": k,
        "initial": width(root),
        "width": width(best),
        "gain": width(root) - width(best),
        "best": best,
        "sha256": checksum(best),
        "primitive_credits": spent,
        "path_edit_budget": path_cap,
        "expansions": len(events),
        "cap": asdict(budget),
        "solver": stats,
        "discoveries": hits,
        "path": steps,
        "trace": events,
    }
