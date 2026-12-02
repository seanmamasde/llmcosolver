"""Monotone, verified warm starts without changing saved graph vertex identities."""

import fcntl
import itertools
import math
from pathlib import Path

import numpy as np

from census import read_json, save_json
from pools import products_exact


def block_system(dimension):
    """Weight-four supports; disjoint triples certify intersections of at most two."""
    triples = {t: i for i, t in enumerate(itertools.combinations(range(dimension), 3))}
    supports = list(itertools.combinations(range(dimension), 4))
    masks = [sum(1 << triples[t] for t in itertools.combinations(s, 3)) for s in supports]
    return supports, masks


def fill_blocks(selected, masks, order):
    selected = list(selected)
    used = 0
    for i in selected:
        if used & masks[i]:
            raise ValueError("overlapping support triples")
        used |= masks[i]
    for i in order:
        if not used & masks[i]:
            selected.append(i)
            used |= masks[i]
    return selected


def initial_blocks(dimension, supports, masks):
    known = set()
    if dimension >= 8:
        known = {tuple(i for i in range(8) if (i & a).bit_count() % 2 == b)
                 for a in range(1, 8) for b in (0, 1)}
    elif dimension == 7:
        known = {tuple(i for i in range(7) if ((i+1) & a).bit_count() % 2)
                 for a in range(1, 8)}
    return fill_blocks([i for i, s in enumerate(supports) if s in known], masks, range(len(masks)))


def block_candidate_ids(pool, supports, selected):
    d = pool["search_parameters"]["dimension"]
    scale = math.isqrt(pool["squared_norm"]) // 2
    if pool["metric_diagonal"] != [1]*d or pool["squared_norm"] != 4*scale*scale:
        raise ValueError("block construction needs a scaled Euclidean norm4 pool")
    lookup = {tuple(v): i for i, v in enumerate(pool["vectors"])}
    vectors = [tuple(2*scale*sign*int(i == j) for i in range(d))
               for j in range(d) for sign in (-1, 1)]
    for index in selected:
        for signs in itertools.product((-1, 1), repeat=4):
            row = [0]*d
            for i, sign in zip(supports[index], signs):
                row[i] = scale*sign
            vectors.append(tuple(row))
    return sorted(lookup[v] for v in vectors)


def validate_ids(pool, ids):
    if not ids or len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= len(pool["vectors"]):
        raise ValueError("invalid warm candidate IDs")
    products, norm = products_exact([pool["vectors"][i] for i in ids], pool["metric_diagonal"])
    if norm != pool["squared_norm"] or np.any((2*products > norm) & ~np.eye(len(ids), dtype=bool)):
        raise ValueError("warm candidate IDs are not an exact clique")


def refresh_warm(out):
    """Use construction, previous incumbents and repair-search improvements."""
    out = Path(out)
    with (out / "warm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pool = read_json(out / "pool.json.gz")
        candidates = [pool["warm_ids"]]
        for path in out.glob("*/status.json"):
            candidates.append(read_json(path).get("best_ids", []))
        if (out / "seed_warm.json").exists():
            candidates.append(read_json(out / "seed_warm.json")["ids"])
        if pool["search_parameters"]["pool"] == "norm4":
            supports, masks = block_system(pool["search_parameters"]["dimension"])
            candidates.append(block_candidate_ids(pool, supports,
                                                   initial_blocks(pool["search_parameters"]["dimension"], supports, masks)))
        ids = sorted(max(candidates, key=len))
        validate_ids(pool, ids)
        if ids != pool["warm_ids"]:
            pool["warm_ids"] = ids
            save_json(out / "pool.json.gz", pool)
        # The v1 native checkpoint is untouched; the resumed solver validates this
        # stronger incumbent and preserves its old DFS stack and output prefix.
        content = " ".join(map(str, ids))+"\n"
        warm = out / "warm.txt"
        if not warm.exists() or warm.read_text() != content:
            temporary = out / "warm.txt.tmp"
            temporary.write_text(content)
            temporary.replace(warm)
        return pool
