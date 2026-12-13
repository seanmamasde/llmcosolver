"""Physical one-point repair tree for minimizing the inclusive width of a supplied k-set."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from numbers import Integral

from extremal.problems.salem_spencer.state import IncrementalSet
from extremal.problems.salem_spencer.verifier import verify

LETTERS = "ABCDEFGHIJKL"


def width(values):
    return max(values) - min(values) + 1 if values else 0


def checked(values):
    values = list(values)
    if not values or any(
        isinstance(x, bool) or not isinstance(x, Integral) for x in values
    ):
        raise ValueError("supply a nonempty list of integer coordinates")
    s = tuple(sorted(map(int, values)))
    ok, _, reason = verify([x - s[0] + 1 for x in s], width(s))
    if not ok:
        raise ValueError(reason)
    return s


def checksum(values):
    return hashlib.sha256(
        (json.dumps(list(values), separators=(",", ":")) + "\n").encode()
    ).hexdigest()


@dataclass(frozen=True)
class Move:
    op: str
    x: int
    width: int
    opens: int
    fit: int
    priority: float

    def action(self):
        return {"op": self.op, "x": self.x}


def menu(root, state, remaining):
    """Return legal physical actions within the original envelope, capped at twelve."""
    gap = len(root) - len(state)
    if remaining <= 0 or gap < 0 or gap > remaining:
        return []
    offset, n = root[0] - 1, width(root)
    source = {x - offset for x in root}
    solver = IncrementalSet(n, (x - offset for x in state))
    remove, add = [], []
    if gap < 3 and remaining >= gap + 2 and len(state) > 1:
        for x in tuple(solver.current):
            solver.remove(x)
            s = solver.current
            w = width(s)
            alt = [a for a in solver.add_options() if a != x]
            fit = min((max(s[-1], a) - min(s[0], a) + 1 for a in alt), default=n + 1)
            opens = sum(
                a not in source and max(s[-1], a) - min(s[0], a) + 1 < n for a in alt
            )
            score = (
                5 * (n - fit) / n
                + 1.8 * (n - w) / n
                + 0.32 * math.log1p(opens)
                - 0.18 * (gap + 1)
            )
            remove.append(Move("remove", x + offset, w, opens, fit, score))
            solver.add(x)
    if 0 < gap <= remaining:
        for x in solver.add_options():
            solver.add(x)
            s = solver.current
            w = width(s)
            after = solver.add_options() if gap > 1 else []
            opens = sum(
                a not in source and max(s[-1], a) - min(s[0], a) + 1 < n for a in after
            )
            fit = (
                w
                if gap == 1
                else min(
                    (max(s[-1], a) - min(s[0], a) + 1 for a in after), default=n + 1
                )
            )
            score = (
                5 * (n - fit) / n
                + 1.8 * (n - w) / n
                + 0.32 * math.log1p(opens)
                - 0.18 * (gap - 1)
                + 0.15 * (x not in source)
            )
            add.append(Move("add", x + offset, w, opens, fit, score))
            solver.remove(x)
    ranked = lambda m: (-m.priority, m.x)
    remove.sort(key=ranked)
    add.sort(key=ranked)
    if add and remove:
        kept = remove[:6] + add[:6]
        rest = sorted(remove[6:] + add[6:], key=ranked)
        kept += rest[: len(LETTERS) - len(kept)]
    else:
        kept = (add or remove)[: len(LETTERS)]
    # Keep menu labels independent of the heuristic's rank.
    return sorted(kept, key=lambda m: (m.x, m.op))


def apply(state, action):
    x = action["x"]
    if action["op"] == "remove" and x in state:
        return tuple(v for v in state if v != x)
    if action["op"] == "add" and x not in state:
        return tuple(sorted((*state, x)))
    raise ValueError(f"illegal physical edit {action}")


def replay(root, actions):
    root = checked(root)
    state = root
    states = [state]
    for a in actions:
        if (
            set(a) != {"op", "x"}
            or type(a["x"]) is not int
            or not root[0] <= a["x"] <= root[-1]
        ):
            raise ValueError(f"invalid action {a}")
        state = checked(apply(state, a))
        if len(state) > len(root):
            raise ValueError("trajectory exceeded target cardinality")
        states.append(state)
    return states


def observation(root, state, moves, remaining):
    fields = [
        "Shrink the inclusive width of the input AP-free set. Finish with exactly k points. Choose one legal edit. Reply with its letter.",
        f"k={len(root)} root_width={width(root)} remaining={remaining}",
        "input=" + ",".join(map(str, root)),
        "now=" + ",".join(map(str, state)),
        "letter edit x next_width new_interior_open one_fill_width",
    ]
    fields.extend(
        f"{letter} {m.op} {m.x} {m.width} {m.opens} {m.fit}"
        for letter, m in zip(LETTERS, moves)
    )
    return "\n".join(fields)


@dataclass
class Node:
    state: tuple
    history: tuple
    actions: tuple
    score: float
    node_id: int = 0


def _standardize(values):
    mean = sum(values) / len(values)
    dev = max(0.20, (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5)
    return [(v - mean) / dev for v in values]


def tree(
    case,
    *,
    horizon=10,
    expansions=25,
    beam=3,
    branch=3,
    policy_weight=0.75,
    retain_tree=False,
):
    """Yield one real model request per expanded state. Retain every visited exact-k incumbent."""
    if min(horizon, expansions, beam, branch) < 1 or not 0 <= policy_weight <= 1:
        raise ValueError("invalid search budget or policy weight")
    root = checked(case["root"])
    start = Node(root, (root,), (), 0.0)
    best = start
    frontier = [start]
    calls = edges = 0
    trace = []
    arrivals = (
        [{"id": 0, "parent": None, "state": root, "depth": 0}] if retain_tree else []
    )
    for depth in range(horizon):
        children = {}
        for node in frontier:
            if calls >= expansions:
                break
            moves = menu(root, node.state, horizon - depth)
            if not moves:
                continue
            lm = yield (root, node.state, moves, horizon - depth)
            calls += 1
            hs = _standardize([m.priority for m in moves])
            if lm is None:
                ranks = hs
            else:
                if len(lm) != len(moves) or not all(math.isfinite(x) for x in lm):
                    raise ValueError("invalid language-model menu scores")
                ranks = [
                    policy_weight * l + (1 - policy_weight) * h
                    for l, h in zip(_standardize(lm), hs, strict=True)
                ]
            choices = sorted(range(len(moves)), key=lambda i: (-ranks[i], i))
            used = []
            child_ids = {}
            for i in choices:
                act = moves[i].action()
                s = apply(node.state, act)
                if s in node.history:
                    continue
                child = Node(
                    s,
                    node.history + (s,),
                    node.actions + (act,),
                    0.60 * node.score + ranks[i],
                    edges + 1,
                )
                if retain_tree:
                    child_ids[i] = child.node_id
                    arrivals.append(
                        {
                            "id": child.node_id,
                            "parent": node.node_id,
                            "state": s,
                            "depth": depth + 1,
                            "action": act,
                            "physical_cost": 1,
                        }
                    )
                if s not in children or child.score > children[s].score:
                    children[s] = child
                if len(s) == len(root) and width(s) < width(best.state):
                    best = child
                edges += 1
                used.append(i)
                if len(used) == branch:
                    break
            trace.append(
                {
                    "depth": depth,
                    "state": node.state,
                    "remaining": horizon - depth,
                    "actions": [m.action() for m in moves],
                    "heuristic": [m.priority for m in moves],
                    "lm_logits": lm,
                    "expanded_indices": used,
                }
            )
            if retain_tree:
                trace[-1].update(
                    parent_id=node.node_id,
                    prompt=observation(root, node.state, moves, horizon - depth),
                    scores=ranks,
                    rank_order=choices,
                    child_ids=child_ids,
                    candidates=[
                        {
                            "action": m.action(),
                            "state": (s := apply(node.state, m.action())),
                            "cost": 1,
                            "score": ranks[i],
                            "child_id": child_ids.get(i),
                            "disposition": "charged"
                            if i in child_ids
                            else "ancestor"
                            if s in node.history
                            else "branch_cap",
                        }
                        for i, m in enumerate(moves)
                    ],
                )
        if not children or calls >= expansions:
            break
        ordered = sorted(
            children.values(), key=lambda child: (-child.score, child.state)
        )
        frontier = ordered[:beam]
        # Keep a sibling with another cardinality so both deeper removal and refill can survive.
        if (
            beam > 1
            and len(frontier) == beam
            and len({len(v.state) for v in frontier}) == 1
        ):
            diverse = next(
                (v for v in ordered[beam:] if len(v.state) != len(frontier[0].state)),
                None,
            )
            if diverse is not None:
                frontier[-1] = diverse
    assert replay(root, best.actions) == list(best.history)
    return {
        **(
            {
                "tree_nodes": arrivals,
                "root_node": 0,
                "best_node": best.node_id,
                "physical_edits": edges,
            }
            if retain_tree
            else {}
        ),
        "id": case.get("id"),
        "family": case.get("family"),
        "seed": case.get("seed"),
        "root": root,
        "k": len(root),
        "initial_width": width(root),
        "best": best.state,
        "width": width(best.state),
        "gain": width(root) - width(best.state),
        "coordinate_sha256": checksum(best.state),
        "path": best.actions,
        "states": best.history,
        "expansions": calls,
        "edges": edges,
        "budget": {
            "horizon": horizon,
            "expansions": expansions,
            "beam": beam,
            "branch": branch,
            "policy_weight": policy_weight,
        },
        "trace": trace,
    }


def solve(cases, score_batch=None, **budget):
    """Batch independent trees; score_batch sees only roots, live states and the legal menu."""
    active = [(i, tree(case, **budget), None) for i, case in enumerate(cases)]
    rows = [None] * len(active)
    while active:
        pending = []
        for i, session, prior in active:
            try:
                request = session.send(prior)
            except StopIteration as end:
                rows[i] = end.value
            else:
                pending.append((i, session, request))
        scores = (
            score_batch([r for _, _, r in pending])
            if pending and score_batch
            else [None] * len(pending)
        )
        active = [(i, s, rank) for (i, s, _), rank in zip(pending, scores, strict=True)]
    return rows
