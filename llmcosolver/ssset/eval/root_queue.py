"""Transactional once-per-pass assignment of distinct starting sets."""

import json
import random
import sqlite3
import time
from pathlib import Path

from .results import checked


class RootQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.execute("PRAGMA busy_timeout=60000")
        self.db.execute("CREATE TABLE IF NOT EXISTS phases (n INTEGER PRIMARY KEY, total INTEGER, "
                        "pass INTEGER, seed INTEGER, target INTEGER, stop_on_hit INTEGER, hit TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS roots (n INTEGER,id INTEGER,state TEXT, "
                        "PRIMARY KEY(n,id),UNIQUE(n,state))")
        self.db.execute("CREATE TABLE IF NOT EXISTS tasks (n INTEGER,pass INTEGER,root INTEGER, "
                         "position INTEGER,status TEXT,shard INTEGER,started REAL,finished REAL, "
                         "reason TEXT,retry INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(n,pass,root))")
        if "retry" not in {row[1] for row in self.db.execute("PRAGMA table_info(tasks)")}:
            self.db.execute("ALTER TABLE tasks ADD COLUMN retry INTEGER NOT NULL DEFAULT 0")
        self.db.execute("CREATE INDEX IF NOT EXISTS work ON tasks(n,pass,status,position)")
        self.db.execute("CREATE TABLE IF NOT EXISTS attempt_history (n INTEGER,pass INTEGER,root INTEGER, "
                        "retry INTEGER,status TEXT,shard INTEGER,started REAL,finished REAL,reason TEXT, "
                        "PRIMARY KEY(n,pass,root,retry))")
        self.db.execute("CREATE TABLE IF NOT EXISTS priority_roots (n INTEGER,root INTEGER,PRIMARY KEY(n,root))")

    def close(self):
        self.db.close()

    def _new_pass(self, n, number, total, seed):
        order = list(range(total))
        random.Random(f"root-pass:{seed}:{n}:{number}").shuffle(order)
        preferred = {row[0] for row in self.db.execute("SELECT root FROM priority_roots WHERE n=?", (n,))}
        if preferred:
            order.sort(key=lambda root: root not in preferred)
        self.db.executemany("INSERT INTO tasks(n,pass,root,position,status) VALUES (?,?,?,?, 'pending')",
                            ((n, number, root, position) for position, root in enumerate(order)))
        self.db.execute("UPDATE phases SET pass=? WHERE n=?", (number, n))

    def prepare(self, n, roots, target, seed, stop_on_hit, *, priority_roots=()):
        values = sorted({checked(n, row) for row in roots})
        if not values:
            raise ValueError("empty root pool")
        preferred = {checked(n, row) for row in priority_roots}
        if not preferred <= set(values):
            raise ValueError("priority roots must be part of the prepared root pool")
        priority_ids = [i for i, value in enumerate(values) if value in preferred]
        self.db.execute("BEGIN IMMEDIATE")
        try:
            existing = self.db.execute("SELECT total,seed,target,stop_on_hit FROM phases WHERE n=?", (n,)).fetchone()
            if existing:
                saved = [tuple(json.loads(r[0])) for r in self.db.execute(
                    "SELECT state FROM roots WHERE n=? ORDER BY id", (n,))]
                if existing != (len(values), seed, target, int(stop_on_hit)) or saved != values:
                    raise ValueError("existing queue pool or policy differs")
                if [r[0] for r in self.db.execute("SELECT root FROM priority_roots WHERE n=? ORDER BY root", (n,))] != priority_ids:
                    raise ValueError("existing queue priority policy differs")
            else:
                self.db.execute("INSERT INTO phases VALUES (?,?,1,?,?,?,NULL)",
                                (n, len(values), seed, target, int(stop_on_hit)))
                self.db.executemany("INSERT INTO roots VALUES (?,?,?)",
                                     ((n, i, json.dumps(v, separators=(",", ":"))) for i, v in enumerate(values)))
                self.db.executemany("INSERT INTO priority_roots VALUES (?,?)", ((n, i) for i in priority_ids))
                self._new_pass(n, 1, len(values), seed)
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return len(values)

    def claim(self, n, shard, count=4):
        if count < 1 or shard < 0:
            raise ValueError("positive batch size and nonnegative shard required")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            total, number, seed, stop, hit = self.db.execute(
                "SELECT total,pass,seed,stop_on_hit,hit FROM phases WHERE n=?", (n,)).fetchone()
            if stop and hit:
                self.db.execute("COMMIT")
                return []
            rows = self.db.execute("SELECT root,retry FROM tasks WHERE n=? AND pass=? AND status='pending' "
                                   "ORDER BY position LIMIT ?", (n, number, count)).fetchall()
            if not rows and not self.db.execute("SELECT 1 FROM tasks WHERE n=? AND pass=? "
                                                "AND status='running' LIMIT 1", (n, number)).fetchone():
                number += 1
                self._new_pass(n, number, total, seed)
                rows = self.db.execute("SELECT root,retry FROM tasks WHERE n=? AND pass=? AND status='pending' "
                                       "ORDER BY position LIMIT ?", (n, number, count)).fetchall()
            result = []
            for root, retry in rows:
                self.db.execute("UPDATE tasks SET status='running',shard=?,started=? "
                                "WHERE n=? AND pass=? AND root=?", (shard, time.time(), n, number, root))
                values = json.loads(self.db.execute("SELECT state FROM roots WHERE n=? AND id=?", (n, root)).fetchone()[0])
                result.append(dict(n=n, pass_id=number, root_id=root, state=values,
                                   seed=seed+n*1000003+(number-1)*total+root+retry*1000000007,
                                   shard=shard, retry=retry))
            self.db.execute("COMMIT")
            return result
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def finish(self, task, interrupted=False, reason=None):
        result = self.db.execute("UPDATE tasks SET status=?,finished=?,reason=? "
                                 "WHERE n=? AND pass=? AND root=? AND status='running' AND shard=?",
                                 ("interrupted" if interrupted else "done", time.time(), reason,
                                  task["n"], task["pass_id"], task["root_id"], task["shard"]))
        if result.rowcount != 1:
            raise ValueError("task was not owned/running or was already completed")

    def record_hit(self, n, values, source):
        values = checked(n, values)
        target = self.db.execute("SELECT target FROM phases WHERE n=?", (n,)).fetchone()[0]
        if len(values) < target:
            raise ValueError("a target hit must attain the requested cardinality")
        payload = dict(n=n, solution=values, time=time.time(), source=source)
        result = self.db.execute("UPDATE phases SET hit=? WHERE n=? AND hit IS NULL", (json.dumps(payload), n))
        return result.rowcount == 1

    def hit(self, n):
        row = self.db.execute("SELECT hit FROM phases WHERE n=?", (n,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def recover_interrupted(self):
        # A crashed in-flight root is not silently issued twice in the same pass.
        # It is explicitly partial; later complete-pool passes can revisit it.
        self.db.execute("UPDATE tasks SET status='interrupted',finished=?,reason='session_interrupted' "
                        "WHERE status='running'", (time.time(),))

    def stats(self, n):
        row = self.db.execute("SELECT total,pass,target,hit FROM phases WHERE n=?", (n,)).fetchone()
        if row is None:
            return None
        total, number, target, hit = row
        counts = dict(self.db.execute("SELECT status,COUNT(*) FROM tasks WHERE n=? AND pass=? GROUP BY status", (n, number)))
        totals = dict(self.db.execute("SELECT status,COUNT(*) FROM tasks WHERE n=? GROUP BY status", (n,)))
        history = dict(self.db.execute("SELECT status,COUNT(*) FROM attempt_history WHERE n=? GROUP BY status", (n,)))
        unique = self.db.execute("SELECT COUNT(*) FROM (SELECT root FROM tasks WHERE n=? AND status!='pending' "
                                 "UNION SELECT root FROM attempt_history WHERE n=?)", (n, n)).fetchone()[0]
        preferred = self.db.execute("SELECT COUNT(*) FROM priority_roots WHERE n=?", (n,)).fetchone()[0]
        return dict(n=n, roots_total=total, pass_id=number, target=target, hit=json.loads(hit) if hit else None,
                    counts={k: counts.get(k, 0) for k in ("pending", "running", "done", "interrupted")},
                    total_claimed=sum(v for k, v in totals.items() if k != "pending")+sum(history.values()),
                    total_completed=totals.get("done", 0),
                    total_interrupted=totals.get("interrupted", 0)+history.get("interrupted", 0),
                    unique_roots_ever=unique, prior_attempts=sum(history.values()), priority_roots=preferred)


def fork_remaining(source, destination, n):
    """Fork a phase stopped by its first hit; retain completed roots and retry partials.

    The source is read-only and may still be running a different phase. Retries
    keep their original root/order IDs and explicit attempt history, but receive
    new sampling seeds. They restart from the root, not a saved in-tree stack.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("continuation queue already exists")
    reader = sqlite3.connect(f"file:{source}?mode=ro", uri=True, timeout=60)
    try:
        reader.execute("BEGIN")
        phase = reader.execute("SELECT n,total,pass,seed,target,stop_on_hit,hit FROM phases WHERE n=?", (n,)).fetchone()
        if not phase or not phase[5] or not phase[6]:
            raise ValueError("source phase must be stopped by its recorded target hit")
        hit = json.loads(phase[6])
        if len(checked(n, hit["solution"])) != phase[4]:
            raise ValueError("source hit does not match the phase target")
        retry = "retry" if "retry" in {r[1] for r in reader.execute("PRAGMA table_info(tasks)")} else "0"
        tasks = reader.execute("SELECT n,pass,root,position,status,shard,started,finished,reason,"+retry+
                               " FROM tasks WHERE n=? ORDER BY pass,position", (n,)).fetchall()
        if any(row[4] == "running" for row in tasks):
            raise ValueError("source phase still has running roots")
        roots = reader.execute("SELECT n,id,state FROM roots WHERE n=? ORDER BY id", (n,)).fetchall()
        if len(roots) != phase[1] or [r[1] for r in roots] != list(range(phase[1])):
            raise ValueError("source root IDs are not a complete stable pool")
        history = (reader.execute("SELECT * FROM attempt_history WHERE n=?", (n,)).fetchall()
                   if reader.execute("SELECT 1 FROM sqlite_master WHERE name='attempt_history'").fetchone() else [])
        priorities = (reader.execute("SELECT * FROM priority_roots WHERE n=?", (n,)).fetchall()
                      if reader.execute("SELECT 1 FROM sqlite_master WHERE name='priority_roots'").fetchone() else [])
        reader.commit()
    finally:
        reader.close()
    destination.parent.mkdir(parents=True, exist_ok=True)
    queue = RootQueue(destination)
    requeued = []
    try:
        queue.db.execute("BEGIN IMMEDIATE")
        queue.db.execute("INSERT INTO phases VALUES (?,?,?,?,?,0,?)", (*phase[:5], phase[6]))
        queue.db.executemany("INSERT INTO roots VALUES (?,?,?)", roots)
        queue.db.executemany("INSERT INTO priority_roots VALUES (?,?)", priorities)
        queue.db.executemany("INSERT INTO attempt_history VALUES (?,?,?,?,?,?,?,?,?)", history)
        for row in tasks:
            value = list(row)
            if row[1] == phase[2] and row[4] == "interrupted":
                queue.db.execute("INSERT INTO attempt_history VALUES (?,?,?,?,?,?,?,?,?)",
                                 (row[0], row[1], row[2], row[9], *row[4:9]))
                value[4:9] = ["pending", None, None, None, "explicit_continuation_retry"]
                value[9] += 1
                requeued.append(row[2])
            queue.db.execute("INSERT INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?)", value)
        queue.db.execute("COMMIT")
        return dict(source=str(source), n=n, pass_id=phase[2], requeued_roots=requeued, stats=queue.stats(n))
    except BaseException:
        queue.db.execute("ROLLBACK")
        raise
    finally:
        queue.close()
