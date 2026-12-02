"""Parallel exact Seidel census with a transactional, bounded-memory frontier."""

import argparse
import fcntl
import json
import math
import multiprocessing
import os
import shutil
import signal
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pynauty
from extremal import get_problem

from census import global_status, save_json, write_witnesses
from fast_geometry import canonical_child_key, extensions, native_library
from geometry import basis_inverse, parse_alpha, seidel_gram, seidel_key
from process_lifecycle import parent_death_signal


def pack(seidel):
    bits = sum((seidel[i][j] == 1) << (i*(i-1)//2+j)
               for i in range(len(seidel)) for j in range(i))
    return bits.to_bytes((len(seidel)*(len(seidel)-1)//2+7)//8, "little")


def unpack(payload, n):
    bits = int.from_bytes(payload, "little")
    s = [[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            s[i][j] = s[j][i] = 1 if bits >> (i*(i-1)//2+j) & 1 else -1
    return s


def extend_parent(task):
    identity, payload, order, spec, dimension = task
    _, alpha = parse_alpha(spec)
    children, attempted = {}, 0
    for child, _ in extensions(unpack(payload, order), alpha, dimension):
        attempted += 1
        key = canonical_child_key(child)
        if key is not None:
            children.setdefault(key, pack(child))
    return identity, list(children.items()), attempted


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "owner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    native_library()
    spec, alpha = parse_alpha(args.alpha)
    problem = get_problem("equiangular_lines", dimension=args.dimension, alpha=spec)
    parameters = {"dimension": args.dimension, "alpha": spec,
                  "algorithm": "canonical-parent-v1", "pynauty": pynauty.__version__}
    path = args.out / "frontier.sqlite"
    existed = path.exists()
    if existed and not args.resume:
        raise ValueError("use --resume for the existing frontier")
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA cache_size=-65536")
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS states (id INTEGER PRIMARY KEY, level INTEGER, "
               "certificate BLOB, payload BLOB, done INTEGER DEFAULT 0, UNIQUE(level,certificate))")
    db.execute("CREATE INDEX IF NOT EXISTS pending ON states(level,done,id)")

    def meta(key, default=None):
        row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(key, value):
        db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    if existed:
        if meta("parameters") != parameters:
            raise ValueError("frontier parameters or canonicalizer version differ")
    else:
        with db:
            set_meta("parameters", parameters)
            set_meta("order", 1)
            db.execute("INSERT INTO states(level,certificate,payload) VALUES (1,?,?)",
                       (seidel_key([[0]]), pack([[0]])))
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    started = time.monotonic()
    prior_seconds = meta("seconds", 0)
    processed, last_status = 0, 0
    reason = "exhausted"
    upper = problem.reference.upper
    ceiling = min(args.max_order, upper) if upper is not None else args.max_order
    pool = None

    def status(reason):
        levels = [{"order": n, "classes": count, "expanded": expanded}
                  for n, count, expanded in db.execute(
                      "SELECT level,COUNT(*),SUM(done) FROM states GROUP BY level ORDER BY level")]
        value = {"parameters": parameters, "levels": levels, "order": meta("order"),
                 "complete": meta("complete", False), "extensions": meta("extensions", 0),
                 "seconds": prior_seconds + time.monotonic()-started, "stop_reason": reason,
                 "database_bytes": sum(p.stat().st_size for p in args.out.glob("frontier.sqlite*")),
                 "workers": args.workers}
        save_json(args.out / "status.json", value)
        return value

    try:
        if args.workers > 1:
            pool = ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=parent_death_signal, initargs=(os.getpid(),))
        while not meta("complete", False):
            order = meta("order")
            if order >= ceiling:
                with db:
                    if order == upper:
                        set_meta("complete", True)
                        reason = "rigorous_upper_bound"
                    else:
                        reason = "order_limit"
                break
            if stopped:
                reason = "signal"
                break
            if args.seconds and time.monotonic()-started >= args.seconds:
                reason = "time_limit"
                break
            if args.max_parents and processed >= args.max_parents:
                reason = "parent_limit"
                break
            if shutil.disk_usage(args.out).free < args.free_gib * 2**30:
                reason = "disk_reserve"
                break
            if sum(p.stat().st_size for p in args.out.glob("frontier.sqlite*")) >= args.database_gib*2**30:
                reason = "database_limit"
                break
            batch = args.workers * args.batch
            if args.max_parents:
                batch = min(batch, args.max_parents-processed)
            parents = db.execute("SELECT id,payload FROM states WHERE level=? AND done=0 "
                                 "ORDER BY id LIMIT ?", (order, batch)).fetchall()
            if not parents:
                has_children = db.execute("SELECT 1 FROM states WHERE level=? LIMIT 1", (order+1,)).fetchone()
                with db:
                    if has_children:
                        set_meta("order", order+1)
                    else:
                        set_meta("complete", True)
                        reason = "no_extension"
                status("running" if has_children else reason)
                continue
            tasks = [(identity, payload, order, args.alpha, args.dimension) for identity, payload in parents]
            results = pool.map(extend_parent, tasks) if pool else map(extend_parent, tasks)
            for identity, children, attempted in results:
                # A parent's children and its completion marker are one transaction.
                # A killed process replays an unfinished parent, never loses a branch.
                with db:
                    db.executemany("INSERT OR IGNORE INTO states(level,certificate,payload) VALUES (?,?,?)",
                                   ((order+1, key, value) for key, value in children))
                    db.execute("UPDATE states SET done=1 WHERE id=?", (identity,))
                    set_meta("extensions", meta("extensions", 0)+attempted)
                processed += 1
            if time.monotonic()-last_status >= 15:
                status("running")
                last_status = time.monotonic()
        with db:
            set_meta("seconds", prior_seconds + time.monotonic()-started)
        progress = status(reason)
        best = db.execute("SELECT MAX(level) FROM states").fetchone()[0]
        count = db.execute("SELECT COUNT(*) FROM states WHERE level=?", (best,)).fetchone()[0]
        witnesses = []
        for identity, payload in db.execute("SELECT id,payload FROM states WHERE level=? ORDER BY certificate LIMIT ?",
                                            (best, args.export_witnesses)):
            seidel = unpack(payload, best)
            solution = {"seidel": seidel, "alpha": spec}
            if not problem.verify(solution):
                raise AssertionError("invalid persisted Seidel witness")
            witnesses.append({"record": "witness", "class_index": identity, "objective": best,
                              "rank": len(basis_inverse(seidel_gram(seidel, alpha))[0]),
                              "global_status": global_status(best, problem.global_reference), "solution": solution})
        complete = meta("complete", False)
        proven = complete or best == upper
        summary = {"problem": "equiangular_lines", "parameters": {"dimension": args.dimension},
                   "search_parameters": {"alpha": spec}, "search_scope": "fixed_angle",
                   "global_enumeration_complete": None, "best_size": best,
                   "instance_optimal_size": best if proven else None, "optimality_proven": proven,
                   "search_enumeration_complete": complete,
                   "enumeration_complete": complete and count <= args.export_witnesses,
                   "output_capped": count > args.export_witnesses,
                   "witness_count": len(witnesses), "geometric_class_count": count,
                   "all_classes_stored_in_database": True, "complete_through_order": meta("order"),
                   "global_status": global_status(best, problem.global_reference),
                   "global_reference": problem.global_reference.as_dict(),
                   "stop_reason": reason, "extensions": progress["extensions"], "seconds": progress["seconds"]}
        write_witnesses(args.out, {"problem": "equiangular_lines", "parameters": {"dimension": args.dimension},
                                  "search_parameters": {"alpha": spec}, "search_scope": "fixed_angle",
                                  "equivalence": "signed_permutation"}, witnesses, summary)
        return summary
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        db.close()
        lock.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, required=True)
    parser.add_argument("--alpha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--max-order", type=int, default=64)
    parser.add_argument("--max-parents", type=int, default=0)
    parser.add_argument("--database-gib", type=float, default=16)
    parser.add_argument("--free-gib", type=float, default=100)
    parser.add_argument("--export-witnesses", type=int, default=64)
    args = parser.parse_args()
    if (min(args.dimension, args.workers, args.batch, args.max_order, args.export_witnesses) < 1
            or args.max_parents < 0 or not all(math.isfinite(x) and x >= 0 for x in
                                              (args.seconds, args.database_gib, args.free_gib))
            or args.database_gib == 0):
        parser.error("invalid limits")
    run(args)


if __name__ == "__main__":
    main()
