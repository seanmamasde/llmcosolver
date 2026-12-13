"""Make source-disjoint width tasks and mine exact, interleaved physical expert paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from extremal.problems.salem_spencer.state import IncrementalSet

from .width_search import apply, checked, checksum, menu, replay, width

FAMILIES = {
    "train": ("shuffled_saturation", "residue_order"),
    "selection": ("reflection_pairs", "cyclic_greedy"),
    "test": ("minimum_damage", "two_block_product"),
}
SEEDS = {"train": 3810000, "selection": 6850000, "test": 9270000}


def orbit(s):
    z = [x - min(s) for x in sorted(s)]
    divisor = math.gcd(*z) or 1
    f = tuple(x // divisor for x in z)
    return min(f, tuple(f[-1] - x for x in reversed(f)))


def overlaps_heldout(states, heldout_orbits):
    """A teacher exposes every state, including its unlabeled terminal."""
    return any(orbit(state) in heldout_orbits for state in states)


def admit_teacher(row, heldout_orbits):
    """Validate physical replay and reject a held-out orbit at any depth before training."""
    root = checked(row["root"])
    states = replay(root, row["actions"])
    if states != list(map(tuple, row["states"])) or len(states) != len(set(states)):
        raise ValueError(f"inconsistent or cyclic teacher {row.get('id')}")
    if len(states[-1]) != len(root) or width(states[-1]) >= width(root):
        raise ValueError(f"teacher {row.get('id')} has no exact-cardinality width gain")
    for index, state in enumerate(states):
        if orbit(state) in heldout_orbits:
            raise ValueError(
                f"teacher {row.get('id')} state {index} matches a held-out affine orbit"
            )
    return states


def source(family, seed):
    known = set(sum(FAMILIES.values(), ())) | {
        "hard_shuffled_saturation",
        "hard_residue_order",
        "sphere_shell",
        "blocked_exchange",
        "quadratic_residue_first",
    }
    if family not in known:
        raise ValueError(f"unknown SSSet source family {family}")
    rng = random.Random(seed)
    n = rng.choice([24, 31, 38, 49, 58, 67, 79, 91])
    if family in (
        "hard_shuffled_saturation",
        "hard_residue_order",
        "sphere_shell",
        "blocked_exchange",
        "quadratic_residue_first",
    ):
        n = rng.choice([105, 129, 153, 173, 201, 221])
    if family == "sphere_shell":
        # Equal squared norm makes any midpoint equality degenerate; base exceeds twice the max digit.
        digits = rng.choice([6, 7, 8])
        radix = rng.randrange(2 * digits - 1, 2 * digits + 4)
        shells = {}
        for x in range(digits):
            for y in range(digits):
                for z in range(digits):
                    shells.setdefault(x * x + y * y + z * z, []).append(
                        1 + x + radix * y + radix * radix * z
                    )
        stock = rng.choice([s for s in shells.values() if len(s) >= 9])
        return checked(
            rng.sample(stock, rng.randint(max(7, len(stock) - 4), len(stock)))
        )
    solver = IncrementalSet(n)
    xs = list(range(1, n + 1))
    rng.shuffle(xs)
    if family in ("residue_order", "hard_residue_order"):
        m = rng.choice((5, 7, 9, 11))
        res = list(range(m))
        rng.shuffle(res)
        xs.sort(key=lambda x: res.index(x % m))
    if family == "quadratic_residue_first":
        p = rng.choice([23, 31, 43, 59, 71, 83])
        residues = {i * i % p for i in range(1, p)}
        xs.sort(key=lambda x: x % p not in residues)
    if family == "two_block_product":
        block = IncrementalSet(rng.randint(9, 20))
        digits = list(range(1, block.n + 1))
        rng.shuffle(digits)
        for x in digits:
            if block.is_addable(x):
                block.add(x)
        stride = rng.randint(2 * block.n + 1, 3 * block.n + 1)
        values = block.current + [stride + x for x in block.current]
        solver = IncrementalSet(max(values), values)
        # Each instance descends from a no-carry product, with a fresh asymmetric perturbation.
        solver.remove(rng.choice(solver.current))
        opens = solver.add_options()
        solver.add(rng.choice(opens))
    elif family == "blocked_exchange":
        # Construct a saturated instance by accepting maximum center-blocking pressure, not minimum damage.
        while opts := solver.add_options():
            probe = rng.sample(opts, min(9, len(opts)))
            scores = []
            for x in probe:
                solver.add(x)
                scores.append(sum(solver.bad[n // 4 : 3 * n // 4]))
                solver.remove(x)
            solver.add(probe[scores.index(max(scores))])
    elif family == "minimum_damage":
        while opts := solver.add_options():
            probe = rng.sample(opts, min(7, len(opts)))
            costs = []
            for x in probe:
                solver.add(x)
                costs.append(-len(solver.add_options()))
                solver.remove(x)
            solver.add(probe[costs.index(min(costs))])
    else:
        for x in xs:
            if not solver.is_addable(x):
                continue
            if family == "reflection_pairs":
                y = n + 1 - x
                if y == x:
                    continue
                solver.add(x)
                if solver.is_addable(y):
                    solver.add(y)
                else:
                    solver.remove(x)
            elif family == "cyclic_greedy":
                proposed = solver.current + [x]
                s = set(proposed)
                if not any(
                    ((2 * b - a - 1) % n + 1) in s for a in s for b in s if a != b
                ):
                    solver.add(x)
            else:
                solver.add(x)
    return checked(solver.current)


def case(family, seed):
    root = source(family, seed)
    return {
        "id": f"{family}-{seed}",
        "family": family,
        "seed": seed,
        "root": list(root),
        "source_orbit": checksum(orbit(root)),
    }


def freeze(out, selection=16, test=32):
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    manifest = {}
    for split, count in [("selection", selection), ("test", test)]:
        rows = []
        tries = 0
        while len(rows) < count:
            family = FAMILIES[split][tries % 2]
            seed = SEEDS[split] + tries
            tries += 1
            row = case(family, seed)
            if row["source_orbit"] in seen or len(row["root"]) < 5:
                continue
            seen.add(row["source_orbit"])
            rows.append(row)
        p = out / f"{split}.jsonl"
        with p.open("x") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        manifest[split] = {
            "rows": len(rows),
            "families": FAMILIES[split],
            "seeds": [r["seed"] for r in rows],
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    (out / "frozen.json").write_text(json.dumps(manifest, indent=2) + "\n")


def expert(row, mode, rng):
    """Require every first refill in a relocation to have been blocked immediately before deletion."""
    root = tuple(row["root"])
    k = len(root)
    n = width(root)
    offset = root[0] - 1
    best = None
    best_rank = None
    shapes = {
        "alternating": ("remove", "add", "remove", "add"),
        "restoration": ("remove", "add", "remove", "add", "remove", "add"),
        "joint": ("remove", "remove", "add", "remove", "add", "add"),
    }
    pattern = shapes[mode]
    cache = {}

    def opts(s, d):
        key = (s, d)
        if key not in cache:
            solver = IncrementalSet(n, [x - offset for x in s])
            legal = {x + offset for x in solver.add_options()}
            cache[key] = (menu(root, s, 10 - d), legal)
        return cache[key]

    # Randomized beam over real edit prefixes. No repeat state or terminal that merely ties an earlier k-set.
    front = [((root,), (), frozenset(), width(root))]
    for d, op in enumerate(pattern):
        pool = []
        for states, actions, prior_open, previous_width in front:
            s = states[-1]
            moves, available = opts(s, d)
            for m in moves:
                if m.op != op:
                    continue
                if (
                    op == "add"
                    and actions[-1]["op"] == "remove"
                    and (m.x in prior_open or m.x == actions[-1]["x"])
                ):
                    continue
                if mode == "restoration" and d == 5 and m.x != actions[0]["x"]:
                    continue
                if op == "add" and m.x in root and mode != "restoration":
                    continue
                if mode == "restoration" and op == "add" and d != 5 and m.x in root:
                    continue
                ns = apply(s, m.action())
                na = actions + (m.action(),)
                if ns in states:
                    continue
                full = len(ns) == k
                if d + 1 == len(pattern):
                    if not full or width(ns) >= previous_width:
                        continue
                    rank = (n - width(ns), rng.random())
                    if best_rank is None or rank > best_rank:
                        best_rank = rank
                        best = (states + (ns,), na)
                else:
                    # The next removal must leave room for real closure; favor endpoint changes without pruning tied prefixes.
                    rank = 0.8 * rng.random() + 0.35 * m.priority
                    if (
                        mode == "restoration"
                        and d == 0
                        and m.x not in (root[0], root[-1])
                    ):
                        rank += 0.25
                    pool.append(
                        (
                            rank,
                            (
                                states + (ns,),
                                na,
                                available,
                                min(previous_width, width(ns))
                                if full
                                else previous_width,
                            ),
                        )
                    )
        rng.shuffle(pool)
        pool.sort(key=lambda p: -p[0])
        front = []
        seen = set()
        for _, item in pool:
            key = (item[0][-1], item[1][0]["x"] if mode == "restoration" else None)
            if key in seen:
                continue
            seen.add(key)
            front.append(item)
            if len(front) == 14:
                break
        if not front and d + 1 < len(pattern):
            break
    if best is None:
        return None
    states, actions = best
    assert list(states) == replay(root, actions) and len(set(states)) == len(states)
    assert len(states[-1]) == k and width(states[-1]) < width(root)
    return dict(
        **row,
        kind=mode,
        actions=actions,
        states=states,
        k=k,
        width=width(states[-1]),
        root_width=n,
        terminal_sha256=checksum(states[-1]),
    )


def train_part(out, part, parts, count):
    if not (0 <= part < parts and count > 0):
        raise ValueError("invalid training shard or count")
    manifest = json.loads((out / "frozen.json").read_text())
    heldout = set()
    for name in ("selection", "test", "supplied"):
        p = out / f"{name}.jsonl"
        if name == "supplied" and not p.exists():
            continue
        content = p.read_bytes()
        if (
            name != "supplied"
            and hashlib.sha256(content).hexdigest() != manifest[name]["sha256"]
        ):
            raise ValueError(f"reserved {name} data changed after freezing")
        heldout.update(orbit(json.loads(s)["root"]) for s in content.splitlines())
    seen = set()
    tally = Counter()
    attempts = 0
    with (out / f"train-{part}.jsonl").open("x") as f:
        while sum(tally.values()) < count and attempts < count * 30:
            i = part + parts * attempts
            attempts += 1
            family = FAMILIES["train"][(i // parts + part) % 2]
            seed = SEEDS["train"] + i
            row = case(family, seed)
            if row["source_orbit"] in seen or orbit(row["root"]) in heldout:
                continue
            mode = ("alternating", "joint", "restoration")[(i // parts + part) % 3]
            episode = expert(row, mode, random.Random(seed + 20000000))
            if episode is None or overlaps_heldout(episode["states"], heldout):
                continue
            admit_teacher(episode, heldout)
            seen.add(row["source_orbit"])
            tally[mode] += 1
            f.write(json.dumps(episode) + "\n")
            f.flush()
    print({"part": part, "attempts": attempts, "accepted": dict(tally)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--count", type=int, default=80)
    a = parser.parse_args()
    if a.stage == "freeze":
        freeze(a.out)
    else:
        train_part(a.out, a.part, a.parts, a.count)


if __name__ == "__main__":
    main()
