"""Read-only progress display for paired predecessor/target evaluation runs."""

import argparse
import gzip
import json
import math
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path


def signature(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def maximum_sets(*pools):
    result, size = set(), 0
    for pool in pools:
        for values in pool:
            value = tuple(sorted(values))
            if len(value) > size:
                size, result = len(value), {value}
            elif len(value) == size:
                result.add(value)
    return result


class Reader:
    """Cache unchanged files and retain only reduced data from large live trees."""

    def __init__(self):
        self.cache = OrderedDict()

    def _read(self, path, loader):
        path = Path(path)
        try:
            stamp = signature(path)
        except FileNotFoundError:
            return None
        key = path, loader.__name__
        entry = self.cache.get(key)
        if entry is None or entry[0] != stamp:
            try:
                entry = stamp, loader(path)
            except FileNotFoundError:
                return None
            self.cache[key] = entry
        self.cache.move_to_end(key)
        while len(self.cache) > 64:
            self.cache.popitem(last=False)
        return entry[1]

    @staticmethod
    def _json(path):
        return json.loads(path.read_text())

    @staticmethod
    def _bank(path):
        return {int(n): maximum_sets(rows)
                for n, rows in json.loads(path.read_text()).items()}

    @staticmethod
    def _live(path):
        pools, indices, timestamps = [], [], []
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                tree = row["full_tree"]
                pools.append(maximum_sets(
                    [node["set"] for node in tree["nodes"]
                     if not node.get("invalid") and not node.get("noop")]
                ))
                indices.append(row["task"][0]["index"])
                timestamps.append(row["time"])
        return dict(sets=maximum_sets(*pools), tree_indices=indices,
                    updated_at=max(timestamps, default=0))

    def json(self, path):
        return self._read(path, self._json)

    def bank(self, path):
        return self._read(path, self._bank)

    def live(self, path):
        return self._read(path, self._live)


def snapshot(output, *, reader=None, now=None, include_live=True):
    reader = reader or Reader()
    now = time.time() if now is None else now
    output = Path(output)
    state = reader.json(output / "state.json")
    if state and state.get("format") in ("ssset-root-coverage-v1", "ssset-timed-coverage-v1"):
        from .coverage_progress import snapshot_coverage

        return snapshot_coverage(output, state, reader, now, include_live)
    baseline = reader.json(output / "eval_results/baseline_summary.json")
    archive = reader.bank(output / "eval_results/best_sets.json")
    if state is None or baseline is None or archive is None:
        raise ValueError("expected state.json and eval_results in the refinement output")
    old = {r["n"]: r for r in baseline["instances"]}
    completed = set(state["completed"])
    current = state.get("current_stage")
    running = state["status"] == "stage_running"
    rows, window, active_metrics, failures = [], None, {}, []
    live_sizes = {n: max(map(len, pool), default=0) for n, pool in archive.items()}
    for index, stage in enumerate(state["stages"]):
        n, goal = stage["n"], stage["goal"]
        root = output / "stages" / f"{index:02d}_goal{goal}_n{n}"
        active = index == current and index not in completed
        pools = [archive.get(n, ())]
        trees, inflight, tokens, ready = 0, 0, 0, 0
        updates = []
        status = "DONE" if index in completed else "RUN" if active and running else "WAIT"
        if index in completed:
            summary = reader.json(root / "summary.json") or {}
            result = summary.get("targets", {}).get(str(n), {})
            trees = result.get("trees_run", 0)
        if active and str(index) in state["attempts"]:
            attempt = state["attempts"][str(index)]
            session = root / "sessions" / f"attempt{attempt}"
            window = reader.json(session / "windows" / f"n_{n}.json")
            for shard in range(8):
                ready += (session / "ready" / f"shard{shard}.json").exists()
                failure = reader.json(session / f"failure_{shard}.json")
                if failure:
                    failures.append(dict(shard=shard, **failure))
                directory = session / f"shard{shard}" / f"n_{n}"
                progress = reader.json(directory / "progress.json")
                if progress is None:
                    continue
                pools.append(progress["best_sets"])
                trees += progress["trees_run"]
                tokens += progress["generated_tokens"]
                updated = progress.get("updated_at") or progress.get("window_start_epoch", now)
                if include_live:
                    batch = progress["batches"]
                    live = reader.live(directory / "live_checkpoints" / f"batch_{batch:06d}" / "live.jsonl.gz")
                    if live:
                        pools.append(live["sets"])
                        inflight += sum(i >= progress["trees_run"] for i in set(live["tree_indices"]))
                        updated = max(updated, live["updated_at"])
                updates.append(updated)
            status = ("ERROR" if failures or state["status"] == "owner_error" else
                      "PAUSED" if not running else "RUN" if window else "WARMUP")
            active_metrics = dict(ready=ready, trees=trees, inflight=inflight, tokens=tokens,
                                  oldest_age_seconds=max((now-t for t in updates), default=None))
        pool = maximum_sets(*pools)
        size = max(map(len, pool), default=0)
        live_sizes[n] = max(live_sizes.get(n, 0), size)
        before = old.get(n, {})
        old_size, old_count = before.get("best_size"), before.get("solution_count")
        if old_size is not None and size > old_size:
            change, added = "NEW BEST", len(pool)
        elif size == old_size and len(pool) >= old_count:
            # The archive retains the entire old pool whenever maximum size ties.
            change, added = "SAME SIZE", len(pool)-old_count
        else:
            change, added = "UNKNOWN", None
        rows.append(dict(index=index, role="PREFIX" if stage["role"] == "predecessor" else "TARGET",
                         n=n, goal=goal, status=status, baseline_size=old_size, size=size,
                         target_size=before.get("known_optimal_size"), baseline_sets=old_count,
                         distinct_sets=len(pool), change=change, new_distinct_sets=added,
                         trees=trees, inflight_trees=inflight))
    pending = [n for n in baseline["unmet"]
               if live_sizes.get(n, 0) < old[n]["known_optimal_size"]]
    return dict(checked_at=now, status=state["status"], pid=state["pid"],
                checkpoint=state.get("identity", {}).get("checkpoint", "?"),
                jobid=state.get("jobid"), current_index=current,
                heartbeat_age_seconds=max(0, now-state["updated_at"]),
                completed_stages=len(completed), total_stages=len(rows),
                generation=state["generation"], published_generation=state["published_generation"],
                roles={role: dict(done=sum(r["status"] == "DONE" for r in rows if r["role"] == role),
                                  total=sum(r["role"] == role for r in rows))
                       for role in ("PREFIX", "TARGET")},
                window=window, active=active_metrics, failures=failures, rows=rows,
                baseline_unmet=baseline["unmet"], live_unmet=pending,
                include_live=include_live)


def _duration(seconds):
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def render(value):
    if value.get("format") in ("ssset-root-coverage-v1", "ssset-timed-coverage-v1"):
        from .coverage_progress import render_coverage

        return render_coverage(value)
    lines = [f"Gemma4 SSSet checkpoint-{value['checkpoint']} refinement | " +
             datetime.fromtimestamp(value["checked_at"]).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")]
    lines.append(f"Job {value['jobid']} | {value['status']} | owner {value['pid']} | "
                 f"heartbeat {value['heartbeat_age_seconds']:.0f}s ago | "
                 f"done {value['completed_stages']}/{value['total_stages']}")
    lines.append("Schedule: paired, each PREFIX followed by its TARGET | " + " | ".join(
        f"{role} {counts['done']}/{counts['total']} done" for role, counts in value["roles"].items()))
    index = value["current_index"]
    if index is not None:
        current = value["rows"][index]
        label = "Last" if current["status"] == "DONE" else "Current"
        lines.append(f"{label}: {current['role']} n={current['n']} for goal n={current['goal']} "
                     f"| step {index+1}/{value['total_stages']}")
    if value["window"]:
        window = value["window"]
        start, end = window["start_epoch"], window["end_epoch"]
        elapsed = min(max(value["checked_at"]-start, 0), end-start)
        finish = datetime.fromtimestamp(end).astimezone().strftime("%m-%d %H:%M:%S %z")
        lines.append(f"Window: {_duration(elapsed)}/{_duration(end-start)} "
                     f"({100*elapsed/(end-start):.1f}%) | remaining {_duration(end-value['checked_at'])} "
                     f"| ends {finish}")
    if value["active"]:
        active = value["active"]
        age = active["oldest_age_seconds"]
        lines.append(f"Shards ready {active['ready']}/8 | failures {len(value['failures'])} | "
                     f"trees {active['trees']:,} committed + {active['inflight']} in current snapshots | "
                     f"tokens {active['tokens']:,}")
        lines.append("Oldest shard observation: " + (f"{max(0, age):.0f}s ago" if age is not None else "pending"))
    lines += ["", f"{'#':>2} {'ROLE':<6} {'n':>3} {'STATE':<6} {'SIZE old->now/opt':<18} "
              f"{'DISTINCT SETS old->now':<25} {'NEW':>12} {'TREES':>8}"]
    for row in value["rows"]:
        old_size = "-" if row["baseline_size"] is None else row["baseline_size"]
        old_count = "-" if row["baseline_sets"] is None else f"{row['baseline_sets']:,}"
        sizes = f"{old_size}->{row['size']}/{row['target_size']}"
        counts = f"{old_count}->{row['distinct_sets']:,}"
        added = row["new_distinct_sets"]
        delta = "?" if added is None else (f"BEST {added:,}" if row["change"] == "NEW BEST" else f"+{added:,}")
        lines.append(f"{row['index']+1:>2} {row['role']:<6} {row['n']:>3} {row['status']:<6} "
                     f"{sizes:<18} {counts:<25} {delta:>12} {row['trees']:>8,}")
    lines += ["", "Distinct sets are deduplicated across archive, GPU shards and live snapshots.",
              "Element order is ignored; translated/reflected sets remain distinct integer sets.",
              "NEW = extra sets at the same size; BEST = all sets at a newly larger size.",
              "Tree runs are search activity, not distinct witness sets or deduplicated tree structures.",
              f"Original unmet: {len(value['baseline_unmet'])} | live unmet: {len(value['live_unmet'])} "
              + ",".join(map(str, value["live_unmet"])),
              f"HF committed generation {value['published_generation']} / local {value['generation']} "
              "(archive/HF updates at stage boundaries)."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", type=float, default=0, metavar="SECONDS")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-live", action="store_true", help="only read committed batch progress")
    args = parser.parse_args()
    if not math.isfinite(args.watch) or args.watch < 0:
        parser.error("watch interval must be finite and nonnegative")
    reader = Reader()
    try:
        while True:
            value = snapshot(args.output, reader=reader, include_live=not args.no_live)
            text = json.dumps(value, indent=2) if args.json else render(value)
            if args.watch and sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(text, flush=True)
            if not args.watch:
                return
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
