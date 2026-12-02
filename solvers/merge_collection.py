"""Incrementally join exact best witnesses; retain bulk censuses in their source DBs."""

import argparse
import fcntl
import gzip
import hashlib
import json
import sqlite3
import time
from fractions import Fraction
from pathlib import Path

from extremal import get_problem, load_witnesses
from extremal.exact import angle

from census import global_status, read_json, save_json
from disk_census import unpack
from geometry import basis_inverse, gram_key, seidel_gram, seidel_key
from pools import products_exact


def canonical_key(problem, solution):
    if problem == "equiangular_lines":
        return json.dumps(solution["alpha"], sort_keys=True).encode()+b"\0"+seidel_key(solution["seidel"])
    palette, omitted, certificate = gram_key([[Fraction(x) for x in r] for r in solution["gram"]])
    return json.dumps([list(map(str, palette)), str(omitted)]).encode()+b"\0"+certificate


class Archive:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "archive.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS witnesses (problem TEXT, dimension INTEGER, scope_key TEXT, "
                        "class_key BLOB, size INTEGER, payload TEXT, PRIMARY KEY(problem,dimension,scope_key,class_key))")
        self.db.execute("CREATE INDEX IF NOT EXISTS witness_sizes ON witnesses(problem,dimension,size)")
        self.db.execute("CREATE TABLE IF NOT EXISTS provenance (problem TEXT, dimension INTEGER, scope_key TEXT, "
                        "class_key BLOB, source TEXT, PRIMARY KEY(problem,dimension,scope_key,class_key,source))")
        self.db.execute("CREATE TABLE IF NOT EXISTS imports (path TEXT PRIMARY KEY, fingerprint TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS presentations (problem TEXT, dimension INTEGER, scope_key TEXT, "
                        "digest BLOB, class_key BLOB, PRIMARY KEY(problem,dimension,scope_key,digest))")

    def add(self, row, source, *, scope_key=None, key=None):
        problem = row["problem"]
        dimension = row["parameters"]["dimension"]
        solution = row["solution"]
        if scope_key is None:
            scope_key = ("angle:"+json.dumps(solution["alpha"], sort_keys=True)
                         if problem == "equiangular_lines" else "global")
        digest = hashlib.sha256(json.dumps(solution, sort_keys=True, separators=(",", ":")).encode()).digest()
        previous = self.db.execute("SELECT class_key FROM presentations WHERE problem=? AND dimension=? AND scope_key=? AND digest=?",
                                   (problem, dimension, scope_key, digest)).fetchone()
        key = previous[0] if previous else key if key is not None else canonical_key(problem, solution)
        identity = (problem, dimension, scope_key, key)
        if not self.db.execute("SELECT 1 FROM witnesses WHERE problem=? AND dimension=? AND scope_key=? AND class_key=?", identity).fetchone():
            instance = get_problem(problem, dimension=dimension)
            if not instance.verify(solution):
                raise ValueError(f"invalid witness from {source}")
            size = instance.objective(solution)
            gram = ([[Fraction(x) for x in r] for r in solution["gram"]] if problem == "kissing_number"
                    else seidel_gram(solution["seidel"], angle(solution["alpha"])))
            record = {"schema": "extremal.witness.v1", "record": "witness", "problem": problem,
                      "parameters": {"dimension": dimension}, "solution": solution, "objective": size,
                      "rank": len(basis_inverse(gram)[0]), "geometry_class": hashlib.sha256(key).hexdigest(),
                      "global_status": global_status(size, getattr(instance, "global_reference", instance.reference)),
                      "enumeration_scope": row.get("search_scope", row.get("enumeration_scope", "collected_witness")),
                      "search_parameters": row.get("search_parameters", {}), "enumeration_complete": False,
                      "global_reference": getattr(instance, "global_reference", instance.reference).as_dict()}
            with self.db:
                self.db.execute("INSERT INTO witnesses VALUES (?,?,?,?,?,?)", (*identity, size, json.dumps(record)))
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO provenance VALUES (?,?,?,?,?)", (*identity, str(source)))
            self.db.execute("INSERT OR IGNORE INTO presentations VALUES (?,?,?,?,?)", (problem, dimension, scope_key, digest, key))

    def changed(self, path):
        stat = path.stat()
        fingerprint = f"{stat.st_size}:{stat.st_mtime_ns}"
        old = self.db.execute("SELECT fingerprint FROM imports WHERE path=?", (str(path),)).fetchone()
        return fingerprint if not old or old[0] != fingerprint else None

    def mark(self, path, fingerprint):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO imports VALUES (?,?)", (str(path), fingerprint))

    def import_primary(self, path, problem):
        fingerprint = self.changed(path)
        if fingerprint:
            for row in load_witnesses(problem, path):
                self.add(row, path)
            self.mark(path, fingerprint)

    def import_case(self, directory):
        path = directory / "summary.json"
        if not path.exists():
            return
        fingerprint = f"{path.stat().st_size}:{path.stat().st_mtime_ns}"
        pool_path = directory / "pool.json.gz"
        if pool_path.exists():
            fingerprint += f":pool:{pool_path.stat().st_mtime_ns}"
        previous = self.db.execute("SELECT fingerprint FROM imports WHERE path=?", (str(path),)).fetchone()
        if previous and previous[0] == fingerprint:
            return
        summary = read_json(path)
        problem = summary.get("problem")
        if problem not in ("kissing_number", "equiangular_lines"):
            return
        context = {"problem": problem, "parameters": summary["parameters"],
                   "search_scope": summary["search_scope"], "search_parameters": summary["search_parameters"]}
        if problem == "kissing_number":
            pool = read_json(directory / "pool.json.gz")
            scope_key = "pool:"+json.dumps(pool["search_parameters"], sort_keys=True)
            products, norm = products_exact([pool["vectors"][i] for i in pool["warm_ids"]], pool["metric_diagonal"])
            warm = {"gram": [[str(Fraction(int(x), norm)) for x in row] for row in products]}
            self.add({**context, "solution": warm}, directory / "warm.txt", scope_key=scope_key)
            db_path = directory / "classes.sqlite"
            with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30) as source:
                indexed = source.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='class_sizes'").fetchone()
                # Old huge tables can be read via their bounded previews until the
                # classifier creates its size index. No multi-million-row Gram scan.
                if indexed or db_path.stat().st_size < 256*1024**2:
                    size = max(len(pool["warm_ids"]), source.execute("SELECT COALESCE(MAX(size),0) FROM classes").fetchone()[0])
                    for key, payload in source.execute("SELECT key,payload FROM classes WHERE size=?", (size,)):
                        self.add({**context, **json.loads(payload)}, db_path, scope_key=scope_key, key=key)
                else:
                    for row in load_witnesses(problem, directory / "witnesses.jsonl.gz"):
                        self.add(row, directory / "witnesses.jsonl.gz", scope_key=scope_key)
        else:
            alpha = summary["search_parameters"]["alpha"]
            db_path = directory / "solutions.sqlite"
            if db_path.exists():
                with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30) as source:
                    for key, size, payload in source.execute("SELECT key,size,payload FROM solutions WHERE size=(SELECT MAX(size) FROM solutions)"):
                        self.add({**context, "solution": {"seidel": unpack(payload, size), "alpha": alpha}}, db_path,
                                 key=json.dumps(alpha, sort_keys=True).encode()+b"\0"+key)
            elif summary.get("search_enumeration_complete"):
                db_path = directory / "frontier.sqlite"
                with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30) as source:
                    for key, payload in source.execute("SELECT certificate,payload FROM states WHERE level=?", (summary["best_size"],)):
                        self.add({**context, "solution": {"seidel": unpack(payload, summary["best_size"]), "alpha": alpha}}, db_path,
                                 key=json.dumps(alpha, sort_keys=True).encode()+b"\0"+key)
            else:
                for row in load_witnesses(problem, directory / "witnesses.jsonl.gz"):
                    self.add(row, directory / "witnesses.jsonl.gz")
        self.mark(path, fingerprint)

    def export(self):
        totals = {}
        queries = {
            "best_known": "w.size=(SELECT MAX(v.size) FROM witnesses v WHERE v.problem=w.problem AND v.dimension=w.dimension)",
            "fixed_angle_best": "w.problem='equiangular_lines' AND w.size=(SELECT MAX(v.size) FROM witnesses v WHERE v.problem=w.problem AND v.dimension=w.dimension AND v.scope_key=w.scope_key)",
            "pool_best": "w.problem='kissing_number' AND w.scope_key LIKE 'pool:%' AND w.size=(SELECT MAX(v.size) FROM witnesses v WHERE v.problem=w.problem AND v.dimension=w.dimension AND v.scope_key=w.scope_key)",
        }
        for name, condition in queries.items():
            count, seen, by_dimension, by_scope = 0, set(), {}, {}
            path = self.out / f"{name}.jsonl.gz"
            temporary = path.with_name(path.name+".tmp")
            with gzip.open(temporary, "wt") as handle:
                for problem, dimension, scope_key, key, size, payload in self.db.execute(
                        "SELECT w.* FROM witnesses w WHERE "+condition+" ORDER BY problem,dimension,scope_key,class_key"):
                    identity = (problem, dimension, key, scope_key if name == "pool_best" else "")
                    if identity in seen:
                        continue
                    seen.add(identity)
                    row = json.loads(payload)
                    row["sources"] = [r[0] for r in self.db.execute(
                        "SELECT DISTINCT source FROM provenance WHERE problem=? AND dimension=? AND class_key=? ORDER BY source",
                        (problem, dimension, key))]
                    handle.write(json.dumps(row)+"\n")
                    count += 1
                    stats = by_dimension.setdefault(f"{problem}/{dimension}", {"size": size, "sizes": {}, "witnesses": 0})
                    stats["size"] = max(stats["size"], size)
                    stats["sizes"][str(size)] = stats["sizes"].get(str(size), 0)+1
                    stats["witnesses"] += 1
                    scope = by_scope.setdefault(f"{problem}/{dimension}/{scope_key}", {"size": size, "witnesses": 0})
                    scope["witnesses"] += 1
            temporary.replace(path)
            totals[name] = {"witness_count": count, "by_dimension": by_dimension, "by_scope": by_scope}
        # Flat per-problem primary exports are directly consumable through
        # extremal.load_witnesses; keep the combined file for inventory tools.
        for problem in ("kissing_number", "equiangular_lines"):
            directory = self.out / problem
            directory.mkdir(exist_ok=True)
            path = directory / "witnesses.jsonl.gz"
            temporary = path.with_name(path.name+".tmp")
            count, geometries = 0, set()
            with gzip.open(self.out / "best_known.jsonl.gz", "rt") as source, gzip.open(temporary, "wt") as target:
                for line in source:
                    row = json.loads(line)
                    if row["problem"] == problem:
                        target.write(line)
                        count += 1
                        geometries.add(row["geometry_class"])
            temporary.replace(path)
            save_json(directory / "manifest.json", {"problem": problem, "witness_count": count,
                      "geometric_class_count_across_dimensions": len(geometries),
                      "global_enumeration_complete": None, "scope": "best collected feasible witnesses; inspect global_status"})
        save_json(self.out / "summary.json", {"format": "joined-geometry-v1", "updated": time.time(),
                  "exports": totals, "global_enumeration_complete": None,
                  "bulk_data": "Complete per-scope states and raw streams remain in the source databases; exports are best witnesses."})
        return totals

    def close(self):
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()


def merge(out, sources, primary=(), seeds=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive = Archive(out)
        try:
            for root in map(Path, primary):
                if root.is_file():
                    archive.import_primary(root, "kissing_number")
                else:
                    for problem in ("kissing_number", "equiangular_lines"):
                        path = root / problem / "witnesses.jsonl.gz"
                        if path.exists():
                            archive.import_primary(path, problem)
            if seeds and seeds.exists() and (fingerprint := archive.changed(seeds)):
                for row in read_json(seeds)["rows"]:
                    archive.add(row, row.get("source", str(seeds)))
                archive.mark(seeds, fingerprint)
            manifest = []
            for source in map(Path, sources):
                for path in sorted(source.glob("*/summary.json")):
                    if path.parent.resolve() == out.resolve():
                        continue
                    archive.import_case(path.parent)
                    summary = read_json(path)
                    if summary.get("problem") in ("kissing_number", "equiangular_lines"):
                        manifest.append({"directory": str(path.parent.resolve()), "summary": summary})
            result = archive.export()
            save_json(out / "source_catalog.json", {"updated": time.time(), "cases": manifest})
            return result
        finally:
            archive.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--primary", type=Path, action="append", default=[])
    parser.add_argument("--seeds", type=Path)
    args = parser.parse_args()
    print(json.dumps(merge(args.out, args.source, args.primary, args.seeds)), flush=True)


if __name__ == "__main__":
    main()
