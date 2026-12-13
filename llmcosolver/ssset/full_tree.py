"""Lossless SSSet repair evidence: actual policy logits, physical arrivals and the complete geometry screen."""

import base64
import zlib
from collections import Counter

from extremal.problems.salem_spencer.blocks import (
    Block,
    cover_mixed,
    cross_hits,
    physical_path,
)

from .block_search import (
    Budget,
    candidate_menu,
    offsets,
    prompt,
    ranked_insertions,
    removal_probes,
    windows,
)
from .width_search import width


def _varint(buf, n):
    while n >= 128:
        buf.append((n & 127) | 128)
        n >>= 7
    buf.append(n)


def _pack(buf):
    return base64.b64encode(zlib.compress(buf, 2)).decode("ascii")


def geometry_tape(root, state, config, primitive_only=False):
    """Every enumerated placement has one status, hit count, cover work and (if feasible) every deleted point."""
    gap = len(root) - len(state)
    groups = []
    total = 0
    counts = Counter()
    for cut in [] if primitive_only else windows(state, config.windows):
        l, r = state[:cut], state[cut:]
        a0, b0 = Block.make(l), Block.make(r)
        deltas = offsets(r[0] - l[-1], config.offsets)
        start = r[0] - l[0]
        # The ordering and delta values plus parent coordinates recover even a rejected tentative child exactly.
        db = bytearray()
        for dx in deltas:
            _varint(db, dx)
        group = {"cut": cut, "deltas": _pack(db), "n": len(deltas), "variants": []}
        for side, flip in ((int(len(r) <= len(l)), False), (0, True), (1, True)):
            a = a0.reflect() if flip and side == 0 else a0
            b = b0.reflect() if flip and side == 1 else b0
            tape = bytearray()
            for dx in deltas:
                h = nodes = 0
                deleted = ()
                if dx == 0 and not flip:
                    code = 0
                else:
                    hit = cross_hits(a, b, start - dx)
                    h = sum(x.bit_count() for x in hit)
                    if h > 6:
                        code = 1
                    elif h and (config.defect <= gap or not config.cover_nodes):
                        code = 2
                    else:
                        deleted, nodes = cover_mixed(
                            a,
                            b,
                            start - dx,
                            hit,
                            limit=config.defect - gap,
                            nodes=config.cover_nodes,
                        )
                        code = 3 if deleted is None else 4
                tape.append(code)
                _varint(tape, h)
                _varint(tape, nodes)
                if code == 4:
                    _varint(tape, len(deleted))
                    for x in deleted:
                        _varint(tape, x)
                counts[code] += 1
                total += 1
            group["variants"].append({"side": side, "flip": flip, "tape": _pack(tape)})
        groups.append(group)
    adds = ranked_insertions(root, state) if gap > 0 else []
    remove = removal_probes(root, state, config)
    return {
        "placement_trials": total,
        "status_counts": counts,
        "groups": groups,
        "all_ranked_insertions": adds,
        "displayed_insertion_probe_cap": config.primitive_probes,
        "removal_probes": remove,
    }


def full_tree(
    result,
    *,
    adapter=None,
    adapter_sha256=None,
    seed=0,
    primitive_only=False,
    arm="model",
    menu_fn=candidate_menu,
    extra_tape=None,
):
    if result.get("menu_protocol") == "exact-refill-v1":
        from .refill_actions import refill_menu, refill_tape

        menu_fn, extra_tape = refill_menu, refill_tape
    elif result.get("menu_protocol") == "edge-rebuild-v1":
        from .edge_reconstruction import edge_menu, edge_tape

        menu_fn, extra_tape = edge_menu, edge_tape
    root = tuple(result["root"])
    b = Budget(**result["cap"])
    ids = {((), root): 0}
    parents = {0: None}
    visited = set()
    nodes = [{"id": 0, "parent": None, "state": root, "depth": 0, "first_credit": 0}]
    exps = []
    raws = 0
    for t, event in enumerate(result["trace"]):
        s = tuple(event["state"])
        chain = tuple(tuple(x) for x in event["parent_actions"])
        assert (chain, s) in ids
        parent = ids[(chain, s)]
        anc = set()
        a = parent
        while a is not None:
            anc.add(tuple(nodes[a]["state"]))
            a = parents[a]
        visited.add(s)
        moves, stats, first = menu_fn(root, s, b, primitive_only=primitive_only)
        assert [list(m.token) for m in moves] == [
            list(m["token"]) for m in event["menu"]
        ]
        assert [m.rank for m in moves] == [q["geom"] for q in event["menu"]]
        assert dict(stats) == dict(event["solver"])
        tape = geometry_tape(root, s, b, primitive_only)
        if extra_tape is not None:
            tape["extension"] = extra_tape(root, s, b)
        raws += tape["placement_trials"]
        charged = {e["i"]: e for e in event["edges"]}
        geom = [m.rank for m in moves]
        ll = event["logits"]
        std = lambda xs: [
            (x - sum(xs) / len(xs))
            / max(0.2, (sum((y - sum(xs) / len(xs)) ** 2 for y in xs) / len(xs)) ** 0.5)
            for x in xs
        ]
        scores = (
            event.get("control_priorities")
            or event.get("selection_scores")
            or (
                geom
                if ll is None
                else [0.7 * l + 0.3 * h for l, h in zip(std(ll), std(geom))]
            )
        )
        order = (
            sorted(range(len(moves)), key=lambda i: (scores[i], -i), reverse=True)
            if event.get("control_priorities")
            else sorted(range(len(moves)), key=lambda i: (-scores[i], moves[i].cost, i))
        )
        new = []
        credit = event["credit_before"]
        taken = 0
        for i in order:
            m = moves[i]
            state = m.state
            edge = charged.get(i)
            key = chain + (m.token,), state
            row = {
                "menu_index": i,
                "action": m.token,
                "coordinates": state,
                "inclusive_width": width(state),
                "k": len(state),
                "physical_cost": m.cost,
                "logit": None if ll is None else ll[i],
                "geometry_score": m.rank,
                "selection_score": scores[i],
                "parent_id": parent,
            }
            if "score_origins" in event:
                row.update(
                    score_origin=event["score_origins"][i],
                    ordinary_selection_score=event["original_scores"][i],
                )
            if edge:
                taken += 1
                credit += m.cost
                assert credit == edge["end_credit"] and tuple(edge["state"]) == state
                idx = len(nodes)
                ids[key] = idx
                parents[idx] = parent
                nodes.append(
                    {
                        "id": idx,
                        "parent": parent,
                        "state": state,
                        "depth": len(chain) + 1,
                        "action": m.token,
                        "first_credit": credit,
                    }
                )
                row.update(
                    disposition="charged",
                    child_id=idx,
                    end_credit=credit,
                    edits=physical_path(s, state),
                )
            else:
                why = (
                    "branch_cap"
                    if taken >= b.branch
                    else "ancestor_or_expanded"
                    if state in anc or state in visited
                    else "physical_credit_cap"
                    if credit + m.cost > b.credits
                    else "path_edit_cap"
                    if m.cost > event.get("path_remaining", b.credits)
                    else "not_selected"
                )
                row.update(disposition=why, child_id=None)
            new.append(row)
        exps.append(
            {
                "expansion": t,
                "parent_id": parent,
                "remaining": b.credits - event["credit_before"],
                "actual_prompt": prompt(
                    root, s, moves, b.credits - event["credit_before"]
                ),
                "menu": event["menu"],
                "policy_logits": ll,
                "rank_order": order,
                "candidates": new,
                "first_blocked": first,
                "geometry": stats,
                "full_screen": tape,
            }
        )
    return {
        "format": "ssset-complete-tree-v1",
        "root": root,
        "k": len(root),
        "start_width": width(root),
        "adapter": adapter,
        "adapter_sha256": adapter_sha256,
        "model_prompt_protocol": "Gemma block-menu-v1 deterministic legal next-token scores",
        "seed": seed,
        "deterministic": True,
        "arm": arm,
        "budget": result["cap"],
        "nodes": nodes,
        "expansions": exps,
        "attempt_count": raws,
        "accepted_primitive_credits": result["primitive_credits"],
        "best": result["best"],
        "best_width": result["width"],
        "best_path": result["path"],
        "best_checksum": result["sha256"],
        "node_identity": "Path arrival ID; a candidate not charged has no child ID. Full child for every scored menu entry is stored. Raw solver trial order is cut/variant/delta index; these uniquely identify every earlier rejected candidate.",
        "screen_encoding": "deltas and tapes use base64(zlib(unsigned LEB128 stream)). For each explicit delta, read one status byte then unsigned outer-hit count and cover-node count. Status 0 no-op, 1 >6 conflicting sites, 2 deficit/cover cap, 3 bounded cover failed, 4 feasible. For 4 read deleted-count then each normalized deleted coordinate. Reconstruct left/right relative to their minima, reflect chosen arm if flagged, set right start to original right_min-left_min-delta, global offset left_min plus delta for side 0. Remove deleted sites before adding global offset. Unscored feasible placements are screened by the documented geometry shortlist; no logit exists for them. Every ranked primitive insertion and the removal probes are recorded.",
    }
