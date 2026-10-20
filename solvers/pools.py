"""Exact common-norm pools and rational metric-preserving Householder copies."""

import fcntl
import json
import signal
import sqlite3
import struct
import time
from fractions import Fraction
from itertools import combinations, product
from math import lcm
from pathlib import Path

import numpy as np
from extremal import get_problem
from extremal.constructions import kissing
from extremal.exact import matrix_rank

from census import global_status, kissing_pool, read_json, save_json, write_witnesses
from geometry import gram_key


def make_pool(dimension, family, copies):
    if family == "norm2":
        if dimension < 2:
            raise ValueError("norm2 needs dimension >= 2")
        vectors = []
        for i, j in combinations(range(dimension), 2):
            for a, b in product((-1, 1), repeat=2):
                row = [0]*dimension
                row[i], row[j] = a, b
                vectors.append(row)
        metric = [1]*dimension
        warm = list(vectors)
    elif family == "norm4":
        _, vectors, ids = kissing_pool(dimension, family)
        metric = [1]*dimension
        warm = [vectors[i] for i in ids]
    elif family == "e8_cut":
        if dimension not in (6, 7, 8):
            raise ValueError("E8 cuts here have dimension 6, 7, or 8")
        _, vectors = kissing(dimension)
        metric = [1]*dimension
        if dimension < 8:
            metric[-1] = 9-dimension
        warm = list(vectors)
    else:
        raise ValueError("unknown pool family")
    if not 1 <= copies <= 2*(dimension-1)+1:
        raise ValueError("copy count exceeds the deterministic reflector family")
    base = [tuple(map(Fraction, v)) for v in vectors]
    rows = dict.fromkeys(base)
    # Each copy is a single exact M-orthogonal reflection, not a floating rotation.
    for index in range(copies-1):
        u = [0]*dimension
        u[0], u[1+index%(dimension-1)] = 1, 2+index//(dimension-1)
        norm = sum(m*x*x for m, x in zip(metric, u))
        for v in base:
            coefficient = Fraction(2*sum(m*x*y for m, x, y in zip(metric, v, u)), norm)
            rows.setdefault(tuple(x-coefficient*y for x, y in zip(v, u)))
    scale = lcm(*(x.denominator for row in rows for x in row))
    integers = [tuple(int(x*scale) for x in row) for row in rows]
    lookup = {row: i for i, row in enumerate(integers)}
    ids = [lookup[tuple(x*scale for x in row)] for row in warm]
    return integers, metric, ids


def products_exact(vectors, metric):
    # The explicit integer bound makes numpy int64 arithmetic exact (no overflow).
    limit = max(abs(x) for row in vectors for x in row)
    if limit*limit*sum(abs(x) for x in metric) >= 2**62:
        raise ValueError("pool coefficients exceed the exact int64 product range")
    a = np.asarray(vectors, dtype=np.int64)
    products = (a*np.asarray(metric, dtype=np.int64)) @ a.T
    norm = int(products[0, 0])
    if norm <= 0 or not np.all(products.diagonal() == norm):
        raise ValueError("pool does not have one positive exact norm")
    return products, norm


def write_graph(path, adjacency):
    n = len(adjacency)
    words = (n+63)//64
    with Path(path).open("wb") as handle:
        handle.write(struct.pack("<QI", 0x31475051434C5845, n))
        for row in adjacency:
            handle.write(int(row).to_bytes(words*8, "little"))


def prepare(out, dimension, family, copies, max_candidates=4096):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    params = {"dimension": dimension, "pool": family, "copies": copies,
              "reflectors": "coordinate-householder-v1"}
    with (out / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out / "pool.json.gz").exists():
            saved = read_json(out / "pool.json.gz")
            if saved["search_parameters"] != params:
                raise ValueError("existing pool parameters differ")
            return saved
        vectors, metric, warm = make_pool(dimension, family, copies)
        if len(vectors) > max_candidates:
            raise ValueError("candidate pool exceeds the configured limit")
        products, norm = products_exact(vectors, metric)
        adjacent = products*2 <= norm
        np.fill_diagonal(adjacent, False)
        # Stable degree ordering is part of the saved graph identity.
        order = sorted(range(len(vectors)), key=lambda i: (-int(adjacent[i].sum()), i))
        reverse = {old: new for new, old in enumerate(order)}
        vectors = [vectors[i] for i in order]
        warm = sorted(reverse[i] for i in warm)
        adjacent = adjacent[np.ix_(order, order)]
        adjacency = [int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
                     for row in adjacent]
        if any(not (adjacency[i] >> j & 1) for k, i in enumerate(warm) for j in warm[:k]):
            raise AssertionError("invalid warm construction")
        write_graph(out / "graph.bin", adjacency)
        (out / "warm.txt").write_text(" ".join(map(str, warm))+"\n")
        result = {"search_parameters": params, "vectors": vectors, "metric_diagonal": metric,
                  "squared_norm": norm, "warm_ids": warm, "candidate_count": len(vectors)}
        save_json(out / "pool.json.gz", result) # published last: preparation commit marker
        return result


def class_database_bytes(out):
    return sum(path.stat().st_size for suffix in ("", "-wal", "-journal")
               for path in [Path(out) / ("classes.sqlite"+suffix)] if path.exists())


def collect(out, *, max_records=128, export_witnesses=64, seconds=0, minimum_target=0, database_bytes=0):
    """Classify only durable output prefixes; retain every raw clique on disk."""
    out = Path(out)
    with (out / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pool = read_json(out / "pool.json.gz")
        params = pool["search_parameters"]
        problem = get_problem("kissing_number", dimension=params["dimension"])
        products, norm = products_exact(pool["vectors"], pool["metric_diagonal"])
        db = sqlite3.connect(out / "classes.sqlite")
        remaining = max_records
        deadline = time.monotonic()+seconds if seconds else float("inf")
        statuses, caught_up, all_caught_up = [], True, True
        stopped = False

        def stop(*_):
            nonlocal stopped
            stopped = True

        old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA cache_size=-65536")
            db.execute("CREATE TABLE IF NOT EXISTS classes (key BLOB PRIMARY KEY, size INTEGER, payload TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS cursors (file TEXT PRIMARY KEY, position INTEGER, count INTEGER)")
            db.set_progress_handler(lambda: int(stopped), 50000)
            try:
                db.execute("CREATE INDEX IF NOT EXISTS class_sizes ON classes(size)")
            except sqlite3.OperationalError:
                if not stopped:
                    raise
                db.rollback()
                return read_json(out / "summary.json") if (out / "summary.json").exists() else None
            finally:
                db.set_progress_handler(None, 0)
            for path in sorted(out.glob("*/status.json")):
                state = read_json(path)
                statuses.append(state)
                raw = path.parent / "cliques.jsonl"
                name = str(raw.relative_to(out))
                cursor = db.execute("SELECT position,count FROM cursors WHERE file=?", (name,)).fetchone()
                position, count = cursor or (0, 0)
                durable = state["checkpoint_output_bytes"]
                if position > durable:
                    raise ValueError("classifier cursor is ahead of the durable search checkpoint")
                if state["mode"] == "target" and state["target"] < minimum_target:
                    # Preserve the raw stream and its old cursor for future archival
                    # classification; do not silently count skipped data as processed.
                    all_caught_up &= position == durable
                    continue
                with raw.open("rb") as handle:
                    handle.seek(position)
                    while handle.tell() < durable and remaining and not stopped and time.monotonic() < deadline:
                        if count % 128 == 0 and database_bytes and class_database_bytes(out) >= database_bytes:
                            remaining = 0
                            break
                        row = json.loads(handle.readline())
                        if handle.tell() > durable:
                            raise ValueError("checkpoint does not end at a record boundary")
                        ids = row["ids"]
                        if not ids or len(ids) != len(set(ids)) or min(ids) < 0 or max(ids) >= len(products):
                            raise AssertionError("invalid native candidate IDs")
                        selected = products[np.ix_(ids, ids)]
                        if np.any((selected*2 > norm) & ~np.eye(len(ids), dtype=bool)):
                            raise AssertionError("native output is not a clique")
                        gram = [[Fraction(int(x), norm) for x in r] for r in selected]
                        palette, omitted, certificate = gram_key(gram)
                        key = json.dumps([list(map(str, palette)), str(omitted)]).encode()+b"\0"+certificate
                        if not db.execute("SELECT 1 FROM classes WHERE key=?", (key,)).fetchone():
                            solution = {"gram": [[str(x) for x in r] for r in gram]}
                            if not problem.verify(solution):
                                raise AssertionError("invalid new kissing geometry")
                            payload = {"record": "witness", "objective": len(ids),
                                       "rank": matrix_rank([pool["vectors"][i] for i in ids]),
                                       "candidate_ids": ids, "solution": solution,
                                       "global_status": global_status(len(ids), problem.reference)}
                            payload["record_source"] = row["record"]
                            db.execute("INSERT INTO classes VALUES (?,?,?)", (key, len(ids), json.dumps(payload)))
                        position, count = handle.tell(), count+1
                        remaining -= 1
                        if count % 128 == 0:
                            with db:
                                db.execute("INSERT OR REPLACE INTO cursors VALUES (?,?,?)", (name, position, count))
                with db:
                    db.execute("INSERT OR REPLACE INTO cursors VALUES (?,?,?)", (name, position, count))
                caught_up &= position == durable
                all_caught_up &= position == durable
            class_count = db.execute("SELECT COUNT(*) FROM classes").fetchone()[0]
            witnesses = [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM classes ORDER BY size DESC,key LIMIT ?", (export_witnesses,))]
            for i, witness in enumerate(witnesses):
                witness["class_index"] = i
            all_targets = [s for s in statuses if s["mode"] == "target"]
            best = max([len(pool["warm_ids"]), *(s["best_size"] for s in statuses),
                        *(s["target"] for s in all_targets if s["witness_count"]),
                        *(w["objective"] for w in witnesses)])
            target = (best if any(s["target"] == best for s in all_targets)
                      else max((s["target"] for s in all_targets), default=None))
            target_states = [s for s in all_targets if s["target"] == target]
            target_complete = bool(target_states) and len(target_states) == target_states[0]["shards"] and all(
                s["complete"] for s in target_states)
            maximum = next((s for s in statuses if s["mode"] == "maximum"), None)
            proven = (maximum is not None and maximum["complete"]) or best == problem.reference.upper
            search_parameters = {**params, "enumeration_target": target}
            summary = {"problem": "kissing_number", "parameters": {"dimension": params["dimension"]},
                       "search_parameters": search_parameters, "search_scope": "finite_coordinate_pool",
                       "global_enumeration_complete": None, "best_size": best,
                       "instance_optimal_size": best if proven else None, "optimality_proven": proven,
                       "target_size": target, "target_enumeration_complete": target_complete,
                       "enumeration_complete": (target_complete and caught_up and proven and target == best
                                                and class_count <= export_witnesses),
                       "output_capped": class_count > export_witnesses,
                        "classification_caught_up": bool(caught_up), "witness_count": len(witnesses),
                        "all_raw_classification_caught_up": bool(all_caught_up),
                        "classification_minimum_target": minimum_target,
                        "target_scopes": {str(t): {"complete": len(rows) == rows[0]["shards"] and all(r["complete"] for r in rows),
                                                    "raw_records": sum(r["witness_count"] for r in rows)}
                                          for t in sorted({s["target"] for s in all_targets})
                                          for rows in [[s for s in all_targets if s["target"] == t]]},
                       "classified_geometric_classes": class_count,
                       "classified_classes_stored_in_database": True,
                       "raw_record_count": sum(s["witness_count"] for s in statuses),
                       "classified_record_count": db.execute("SELECT COALESCE(SUM(count),0) FROM cursors").fetchone()[0],
                       "candidate_count": pool["candidate_count"], "nodes": sum(s["nodes"] for s in statuses),
                       "global_status": global_status(best, problem.reference),
                       "global_reference": problem.reference.as_dict(),
                       "stop_reason": "target_exhausted" if target_complete else "partial_search"}
            write_witnesses(out, {"problem": "kissing_number", "parameters": {"dimension": params["dimension"]},
                                  "search_parameters": search_parameters, "search_scope": "finite_coordinate_pool",
                                  "equivalence": "point_permutation"}, witnesses, summary)
            return summary
        finally:
            db.close()
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Incrementally classify durable native clique output")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=int, default=512)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--minimum-target", type=int, default=0)
    parser.add_argument("--database-bytes", type=int, default=0)
    args = parser.parse_args()
    if args.records < 1 or not np.isfinite(args.seconds) or args.seconds < 0:
        parser.error("invalid record or time limit")
    if args.minimum_target < 0 or args.database_bytes < 0:
        parser.error("minimum target cannot be negative")
    collect(args.out, max_records=args.records, seconds=args.seconds, minimum_target=args.minimum_target,
            database_bytes=args.database_bytes)
