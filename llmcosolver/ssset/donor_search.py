"""Prospective choice of physical donor sections followed by the same width-repair decoder."""

from __future__ import annotations

import time
from math import isfinite

from extremal.problems.salem_spencer.blocks import Block, physical_path

from .block_search import LETTERS, Budget, tree
from .width_search import checked, checksum, width


def _standardize(values):
    mean = sum(values) / len(values)
    sd = max(0.01, (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5)
    return [(v - mean) / sd for v in values]


def donor_table(case):
    """Summarize isolated arms only. No mixed-arm AP tests, placement solutions or target width."""
    root = tuple(case["root"])
    if not root or not 1 <= len(case["options"]) <= len(LETTERS):
        raise ValueError("a nonempty root and a bounded donor menu are required")
    initial_width = width(root)
    k = len(root)
    rootset = set(root)
    rows = []
    geom = []
    for d in case["options"]:
        s = tuple(d["coordinates"])
        cut = d["initial_cut"]
        if type(cut) is not int or not 0 < cut < len(s) or len(s) != k:
            raise ValueError("donor cut or cardinality does not match the case")
        if tuple(sorted(set(s))) != s or width(s) != initial_width:
            raise ValueError("all donor layouts must start at the same inclusive width")
        parts = [Block.make(s[:cut]), Block.make(s[cut:])]
        left, right = parts
        rays = [(a.extensions >> a.span).bit_count() for a in parts]
        ray_density = [x / (2 * a.span + 1) for x, a in zip(rays, parts)]
        switch = len(rootset ^ set(s))
        guarantee = max(2 * left.span + right.span, left.span + 2 * right.span) + 2
        score = (
            -5 * guarantee / initial_width - 0.36 * sum(ray_density) - 0.10 * switch / k
        )
        geom.append(score)
        rows.append(
            {
                "cut": cut,
                "counts": [len(a.values) for a in parts],
                "widths": [a.span + 1 for a in parts],
                "ray_permille": [round(x * 1000) for x in ray_density],
                "guaranteed_width": guarantee,
                "switch_edits": switch,
                "common": len(rootset & set(s)),
                "left_rank": d["left_rank"],
                "right_rank": d["right_rank"],
                "right_reflect": d["right_reflect"],
                "geom": score,
            }
        )
    text = [
        "Choose two promising donor sections for fixed-cardinality AP-free width repair. Select a letter for a donor pair. Only separate donor features are available. A smaller universal join and fewer blocked-ray sites leave room to shorten the join or refill after a displacement.",
        f"k={k} starting inclusive width={initial_width}",
        "letter split point counts spans outer-ray-per-thousand guaranteed-width physical-switch-edits retained",
    ]
    for ch, r in zip(LETTERS, rows):
        text.append(
            f"{ch} {r['cut']} {r['counts']} {r['widths']} {r['ray_permille']} {r['guaranteed_width']} {r['switch_edits']} {r['common']}"
        )
    return rows, geom, "\n".join(text)


def choose(case, logits=None, picks=2):
    rows, heuristic, text = donor_table(case)
    if type(picks) is not int or not 1 <= picks <= len(rows):
        raise ValueError("requested donor count exceeds the menu")
    if logits is None:
        scores = heuristic
    else:
        if len(logits) != len(heuristic) or not all(isfinite(x) for x in logits):
            raise ValueError("invalid donor-choice model scores")
        scores = [
            0.7 * l + 0.3 * g
            for l, g in zip(_standardize(logits), _standardize(heuristic), strict=True)
        ]
    ranked = sorted(
        range(len(scores)), key=lambda i: (-scores[i], rows[i]["switch_edits"], i)
    )
    return {
        "id": case["id"],
        "root_sha256": checksum(case["root"]),
        "option_orbits": [o["root_shape"] for o in case["options"]],
        "menu": rows,
        "prompt": text,
        "logits": logits,
        "scores": scores,
        "ranked": ranked,
        "picks": ranked[:picks],
        "observed_ns": time.time_ns(),
    }


def follow(case, decision, settings, scorer=None, *, clock=time.time_ns):
    root = checked(case["root"])
    k = len(root)
    base = width(root)
    total = 0
    best = root
    discover = []
    branches = []
    span_budget = 4 * k + 32
    floor = settings["floor"]
    picks = decision["picks"]
    if decision["id"] != case["id"] or decision["root_sha256"] != checksum(root):
        raise ValueError("donor decision belongs to another starting set")
    if (
        not picks
        or len(set(picks)) != len(picks)
        or any(type(i) is not int or not 0 <= i < len(case["options"]) for i in picks)
    ):
        raise ValueError("invalid or repeated donor selection")
    if type(floor) is not int or not 0 <= floor <= k:
        raise ValueError("invalid minimum retained cardinality")
    for ix in picks:
        d = case["options"][ix]
        s = checked(d["coordinates"])
        switch = physical_path(root, s)
        retained = set(root) & set(s)
        if min(len(retained), len(s)) < floor or len(s) != k or width(s) != base:
            raise ValueError("ineligible donor branch")
        if len(switch) >= span_budget:
            raise ValueError("donor exceeds assigned primitive credits")
        cfg = Budget(
            windows=settings["windows"],
            offsets=settings["offsets"],
            cover_nodes=settings["cover_nodes"],
            defect=2,
            expansions=settings["expansions"],
            branch=settings["branch"],
            credits=span_budget - len(switch),
            depth=settings["depth"],
            primitive_probes=6,
        )
        selected_time = clock()
        local = tree(
            {"id": case["id"], "family": case["family"], "root": s},
            cfg,
            minimum_retained=floor,
            clock=clock,
        )
        value = None
        while True:
            try:
                r = local.send(value)
            except StopIteration as end:
                result = end.value
                break
            value = scorer([r])[0] if scorer else None
        before = total
        total += len(switch)
        offset = total
        for ev in result["trace"]:
            for e in ev["edges"]:
                t = e["state"]
                w = width(t)
                if len(t) == k and w < width(best):
                    best = tuple(t)
                    discover.append(
                        {
                            "credit": offset + e["end_credit"],
                            "width": w,
                            "coordinates": t,
                            "option": ix,
                            "observed_ns": e["observed_ns"],
                        }
                    )
        total += result["primitive_credits"]
        branches.append(
            {
                "option": ix,
                "credit_before": before,
                "start_ns": selected_time,
                "switch": switch,
                "switch_cost": len(switch),
                "minimum_switch_cardinality": len(retained),
                "tree": result,
            }
        )
    return {
        "id": case["id"],
        "wave": case["wave"],
        "family": case["family"],
        "k": k,
        "root": root,
        "initial": base,
        "width": width(best),
        "best": best,
        "gain": base - width(best),
        "sha256": checksum(best),
        "credits": total,
        "credit_cap": span_budget * len(decision["picks"]),
        "decision": decision,
        "branches": branches,
        "discoveries": discover,
        "finish_ns": clock(),
    }
