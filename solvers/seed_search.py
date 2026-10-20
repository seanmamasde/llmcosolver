"""Persistent bounded repair searches, seeded by existing exact constructions.

These searches improve feasible lower bounds and diversity. They never claim
exhaustive enumeration. The independent disk census remains the proof path.
"""

import argparse
import fcntl
import gzip
import json
import random
import signal
import sqlite3
import time
from pathlib import Path

from extremal import get_problem, load_witnesses
from extremal.constructions import equiangular

from census import global_status, read_json, save_json, write_witnesses
from disk_census import pack, unpack
from fast_geometry import extensions
from geometry import basis_inverse, parse_alpha, seidel_gram, seidel_key
from warm_start import block_candidate_ids, block_system, fill_blocks, initial_blocks, validate_ids


def tuples(value):
    return tuple(map(tuples, value)) if isinstance(value, list) else value


def principal(seidel, ids):
    return [[seidel[i][j] for j in ids] for i in ids]


def hyperplane_cuts(seidel, pairs):
    """Normals u_p +/- u_q lie in the parent span and lower its rank by >=1."""
    n = len(seidel)
    for p, q in pairs:
        for orientation in (-1, 1):
            ids = [i for i in range(n) if i not in (p, q)
                   and seidel[i][p] == orientation*seidel[i][q]]
            if ids:
                yield principal(seidel, ids)


def prepare_seeds(out, sources, *, lowest_cut_dimension=11, beam=2, include_golden=True):
    """Join existing EQL witnesses and verified hyperplane cuts of the golden 276."""
    out = Path(out)
    if out.exists():
        return read_json(out)
    rows, seen = [], set()

    def add(d, solution, source):
        identity = (d, json.dumps(solution["alpha"], sort_keys=True), seidel_key(solution["seidel"]))
        if identity in seen:
            return
        problem = get_problem("equiangular_lines", dimension=d)
        if not problem.verify(solution):
            raise ValueError("invalid source/cut seed")
        seen.add(identity)
        rows.append({"schema": "extremal.witness.v1", "record": "witness", "problem": "equiangular_lines",
                     "parameters": {"dimension": d}, "solution": solution,
                     "objective": len(solution["seidel"]), "source": source,
                     "global_status": global_status(len(solution["seidel"]), problem.reference)})

    for source in map(Path, sources):
        for path in sorted(source.rglob("witnesses.jsonl.gz")):
            if not (path.parent.name.startswith(("eq_", "lines_")) or path.parent.name == "equiangular_lines"):
                continue
            for row in load_witnesses("equiangular_lines", path):
                add(row["parameters"]["dimension"], row["solution"], str(path))
    if not include_golden:
        value = {"format": "exact-geometry-seeds-v1", "rows": rows}
        save_json(out, value)
        return value
    _, golden = equiangular(23)
    add(23, golden, "existing_golden_construction:d23")
    frontier = [golden["seidel"]]
    rng = random.Random(20261009)
    for d in range(22, lowest_cut_dimension-1, -1):
        candidates = []
        for parent in frontier:
            pairs = {(0, j) for j in range(1, min(len(parent), 17))}
            pairs.update(tuple(sorted(rng.sample(range(len(parent)), 2))) for _ in range(16))
            candidates.extend(hyperplane_cuts(parent, sorted(pairs)))
        candidates.sort(key=len, reverse=True)
        unique = {}
        for child in candidates:
            key = seidel_key(child)
            if key not in unique:
                unique[key] = child
                add(d, {"seidel": child, "alpha": "1/5"}, "verified_hyperplane_cut_of_d23")
                if len(unique) == beam:
                    break
        frontier = list(unique.values())
        print(json.dumps({"seed_dimension": d, "sizes": [len(s) for s in frontier]}), flush=True)
    value = {"format": "exact-geometry-seeds-v1", "rows": rows}
    save_json(out, value)
    return value


def run_blocks(args):
    pool = read_json(args.pool / "pool.json.gz")
    dimension = pool["search_parameters"]["dimension"]
    supports, masks = block_system(dimension)
    path = args.out / "state.json"
    state = read_json(path) if path.exists() else {}
    rng = random.Random(args.seed)
    if state:
        if state["dimension"] != dimension:
            raise ValueError("block search dimension changed")
        rng.setstate(tuples(state["rng"]))
    best = state.get("best", initial_blocks(dimension, supports, masks))
    current = state.get("current", best)
    iterations = state.get("iterations", 0)
    deadline, last_save = time.monotonic()+args.seconds, 0.0

    def checkpoint():
        ids = block_candidate_ids(pool, supports, best)
        validate_ids(pool, ids)
        save_json(args.pool / "seed_warm.json", {"ids": ids, "blocks": [supports[i] for i in best],
                                                "iterations": iterations, "source": "exact_weight4_block_repair"})
        save_json(path, {"dimension": dimension, "best": best, "current": current,
                         "iterations": iterations, "rng": rng.getstate()})
        save_json(args.out / "status.json", {"complete": False, "search_scope": "seeded_block_repair",
                                              "best_size": len(ids), "iterations": iterations,
                                              "updated": time.time(), "stop_reason": "slice"})

    initial = iterations
    while not args.stopped() and time.monotonic() < deadline:
        if args.iterations and iterations-initial >= args.iterations:
            break
        origin = best if rng.random() < .25 else current
        removed = rng.randint(1, max(1, len(origin)//2))
        retained = rng.sample(origin, max(0, len(origin)-removed))
        order = list(range(len(masks)))
        rng.shuffle(order)
        candidate = fill_blocks(retained, masks, order)
        if len(candidate) >= len(current) or rng.random() < .12:
            current = candidate
        if len(candidate) > len(best):
            best = candidate
        iterations += 1
        if time.monotonic()-last_save >= 15:
            checkpoint()
            last_save = time.monotonic()
    checkpoint()


def run_lines(args):
    spec, alpha = parse_alpha(args.alpha)
    problem = get_problem("equiangular_lines", dimension=args.dimension, alpha=spec)
    identity = {"dimension": args.dimension, "alpha": spec, "samples": args.samples,
                "algorithm": "seeded-delete-extend-v1", "capacity": args.capacity}
    path = args.out / "state.json"
    state = read_json(path) if path.exists() else {"identity": identity, "iterations": 0}
    if state["identity"] != identity:
        raise ValueError("seeded search parameters changed")
    rng = random.Random(args.seed)
    if "rng" in state:
        rng.setstate(tuples(state["rng"]))
    db = sqlite3.connect(args.out / "solutions.sqlite")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS solutions (key BLOB PRIMARY KEY, size INTEGER, rank INTEGER, payload BLOB)")
    db.execute("CREATE INDEX IF NOT EXISTS solution_sizes ON solutions(size)")

    def store(seidel):
        current_best = db.execute("SELECT MAX(size) FROM solutions").fetchone()[0]
        if current_best is not None and len(seidel) < current_best-4:
            return
        key = seidel_key(seidel)
        if db.execute("SELECT 1 FROM solutions WHERE key=?", (key,)).fetchone():
            return
        solution = {"seidel": seidel, "alpha": spec}
        if not problem.verify(solution):
            raise ValueError("invalid exact seeded-search witness")
        rank = len(basis_inverse(seidel_gram(seidel, alpha))[0])
        with db:
            db.execute("INSERT INTO solutions VALUES (?,?,?,?)", (key, len(seidel), rank, pack(seidel)))
            # Keep a bounded near-best reservoir; the archive is size-monotone.
            db.execute("DELETE FROM solutions WHERE size < (SELECT MAX(size)-4 FROM solutions)")
            db.execute("DELETE FROM solutions WHERE rowid IN (SELECT rowid FROM solutions ORDER BY size DESC,key LIMIT -1 OFFSET ?)",
                       (args.capacity,))

    for row in read_json(args.seeds)["rows"]:
        if row["solution"]["alpha"] == spec and row["parameters"]["dimension"] <= args.dimension:
            store(row["solution"]["seidel"])
    if args.archive and args.archive.exists():
        for row in load_witnesses("equiangular_lines", args.archive):
            if row["solution"]["alpha"] == spec and row["parameters"]["dimension"] <= args.dimension:
                store(row["solution"]["seidel"])
    if not db.execute("SELECT 1 FROM solutions LIMIT 1").fetchone():
        store([[0]])
    size, payload = db.execute("SELECT size,payload FROM solutions ORDER BY size DESC,key LIMIT 1").fetchone()
    current = state.get("current", unpack(payload, size))
    if not problem.verify({"seidel": current, "alpha": spec}):
        raise ValueError("invalid persisted repair state")
    deadline, last_save = time.monotonic()+args.seconds, 0.0

    def checkpoint():
        state.update(rng=rng.getstate(), current=current)
        save_json(path, state)
        best = db.execute("SELECT MAX(size) FROM solutions").fetchone()[0]
        witnesses = []
        for key, n, rank, payload in db.execute("SELECT * FROM solutions WHERE size=? ORDER BY key LIMIT 64", (best,)):
            witnesses.append({"record": "witness", "objective": n, "rank": rank,
                              "solution": {"seidel": unpack(payload, n), "alpha": spec},
                              "global_status": global_status(n, problem.global_reference)})
        summary = {"problem": "equiangular_lines", "parameters": {"dimension": args.dimension},
                   "search_parameters": {"alpha": spec, "samples_per_extension": args.samples},
                   "search_scope": "seeded_delete_extend", "best_size": best,
                   "optimality_proven": best == problem.reference.upper,
                   "search_enumeration_complete": False, "enumeration_complete": False,
                   "global_enumeration_complete": None, "global_reference": problem.global_reference.as_dict(),
                   "global_status": global_status(best, problem.global_reference),
                   "geometric_class_count": db.execute("SELECT COUNT(*) FROM solutions WHERE size=?", (best,)).fetchone()[0],
                   "reservoir_count": db.execute("SELECT COUNT(*) FROM solutions").fetchone()[0],
                   "reservoir_capacity": args.capacity, "iterations": state["iterations"],
                   "stop_reason": "signal" if args.stopped() else "time_slice"}
        write_witnesses(args.out, {"problem": summary["problem"], "parameters": summary["parameters"],
                                  "search_parameters": summary["search_parameters"],
                                  "search_scope": summary["search_scope"]}, witnesses, summary)
        save_json(args.out / "status.json", {**summary, "complete": False, "updated": time.time()})

    initial = state["iterations"]
    try:
        checkpoint()
        while not args.stopped() and time.monotonic() < deadline:
            if args.iterations and state["iterations"]-initial >= args.iterations:
                break
            chosen, count = None, 0
            if len(current) < problem.reference.upper:
                for child, _ in extensions(current, alpha, args.dimension, samples=args.samples, seed=rng.getrandbits(64)):
                    count += 1
                    if rng.randrange(count) == 0:
                        chosen = child
            if chosen is not None:
                current = chosen
                best = db.execute("SELECT MAX(size) FROM solutions").fetchone()[0]
                if len(current) >= best-4:
                    store(current)
            else:
                if rng.random() < .6:
                    count = db.execute("SELECT COUNT(*) FROM solutions").fetchone()[0]
                    n, payload = db.execute("SELECT size,payload FROM solutions ORDER BY size DESC,key LIMIT 1 OFFSET ?",
                                            (rng.randrange(count),)).fetchone()
                    current = unpack(payload, n)
                maximum_drop = max(1, len(current)//(2 if rng.random() < .2 else 8))
                keep = max(1, len(current)-rng.randint(1, maximum_drop))
                current = principal(current, sorted(rng.sample(range(len(current)), keep)))
            state["iterations"] += 1
            if time.monotonic()-last_save >= 15:
                checkpoint()
                last_save = time.monotonic()
        checkpoint()
    finally:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "blocks", "lines"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--seeds", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--dimension", type=int)
    parser.add_argument("--alpha")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--iterations", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare_seeds(args.out, args.source)
        return
    if args.seconds <= 0 or args.capacity < 1 or not 1 <= args.samples <= 1000000 or args.iterations < 0:
        parser.error("invalid search limits")
    if args.mode == "blocks" and args.pool is None or args.mode == "lines" and (args.dimension is None or args.alpha is None or args.seeds is None):
        parser.error("missing pool or line-search parameters")
    args.out.mkdir(parents=True, exist_ok=True)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    args.stopped = lambda: stopped
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    with (args.out / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (run_blocks if args.mode == "blocks" else run_lines)(args)


if __name__ == "__main__":
    main()
