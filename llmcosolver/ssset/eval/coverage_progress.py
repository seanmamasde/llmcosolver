"""Read-only root-pass coverage and best-set reporting."""

from datetime import datetime
from pathlib import Path

from .progress import _duration, maximum_sets


def snapshot_coverage(output, state, reader, now, include_live):
    baseline = reader.json(output / "baseline_summary.json")
    bank = reader.bank(output / "eval_results/best_sets.json")
    before = {row["n"]: row for row in baseline["instances"]}
    session = output / state["session"]
    rows, failures = [], []
    shards = state.get("shards", 8)
    durations = state.get("stage_seconds")
    seed_file = state.get("identity", {}).get("seed_file")
    jumps = reader.json(Path(seed_file))["pools"] if seed_file else {}
    stop_after_first_hit = state.get("stop_after_first_hit", len(state["targets"]) > 1)
    ready = sum((session/"ready"/f"shard{i}.json").exists() for i in range(shards))
    for shard in range(shards):
        error = reader.json(session / f"failure_{shard}.json")
        if error:
            failures.append(dict(shard=shard, **error))
    for position, n in enumerate(state["targets"]):
        window = state.get("windows", {}).get(str(n))
        stats = state["coverage"].get(str(n))
        candidates = [bank[n]]
        if stats and stats["hit"]:
            candidates.append([stats["hit"]["solution"]])
        tokens, trees, active_roots = 0, 0, []
        for shard in range(shards):
            directory = session / f"shard{shard}" / f"n_{n}"
            progress = reader.json(directory / "progress.json")
            if progress:
                candidates.append(progress["best_sets"])
                tokens += progress["generated_tokens"]
                trees += progress["trees_run"]
                active_roots += progress.get("active_roots", [])
                if include_live and progress.get("active_roots"):
                    live = reader.live(directory / progress.get("live_checkpoint",
                        f"live_checkpoints/batch_{progress['batches']:06d}/live.jsonl.gz"))
                    if live:
                        candidates.append(live["sets"])
        pool = maximum_sets(*candidates)
        size = max(map(len, pool), default=0)
        old_size, old_count = before[n]["best_size"], before[n]["solution_count"]
        increased = size > old_size
        added = len(pool) if increased else len(pool)-old_count if size == old_size else None
        if n in state["phase_completed"]:
            status = "DONE" if durations else "SOLVED"
        elif n != state["current_n"]:
            status = "WAIT"
        elif state["status"] in ("worker_failed", "owner_error"):
            status = "ERROR"
        elif state["status"] == "completed_allocation":
            status = "TIME END"
        elif state["status"] == "stopped":
            status = "STOPPED"
        elif stop_after_first_hit and n == state["targets"][0] and stats and stats["hit"]:
            status = "HANDOFF"
        else:
            status = "WARMUP" if ready != shards else "SEEDING" if durations and not window else "RUN"
        counts = stats["counts"] if stats else {}
        total = stats["roots_total"] if stats else None
        rows.append(dict(n=n, source_n=jumps[str(n)]["source_n"] if jumps else n-1, status=status, stats=stats,
                          seed_pool=state.get("seed_pools", {}).get(str(n)),
                          window=window, budget_seconds=durations[position] if durations else None,
                         baseline_size=old_size, size=size,
                         target_size=before[n]["known_optimal_size"] or jumps.get(str(n), {}).get("target_size"),
                         baseline_sets=old_count, distinct_sets=len(pool), new_distinct_sets=added,
                         change="NEW BEST" if increased else "SAME SIZE", trees=trees, tokens=tokens,
                         claimed_this_pass=total-counts["pending"] if stats else 0,
                          unique_roots_ever=stats.get("unique_roots_ever", total if stats["pass_id"] > 1 else total-counts["pending"]) if stats else 0))
    return dict(format=state["format"], checked_at=now, status=state["status"],
                jobid=state["jobid"], pid=state["pid"], current_n=state["current_n"],
                deadline=state["deadline"], search_deadline=state["search_deadline"],
                 heartbeat_age_seconds=max(0, now-state["updated_at"]), ready=ready, failures=failures,
                  shards=shards, stop_after_first_hit=stop_after_first_hit,
                 stage_seconds=durations, external_seeds=bool(jumps),
                generation=state["generation"], published_generation=state["published_generation"], rows=rows)


def render_coverage(value):
    stamp = datetime.fromtimestamp(value["checked_at"]).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    end = datetime.fromtimestamp(value["search_deadline"]).astimezone().strftime("%m-%d %H:%M:%S %z")
    first = value["rows"][0]["n"]
    timed = bool(value.get("stage_seconds"))
    external = value.get("external_seeds")
    if timed:
        plan = ("seed external records -> " if external else f"seed n={first-1} -> ") + " -> ".join(
            f"{r['n']} ({_duration(r['budget_seconds']) if r['budget_seconds'] is not None else 'remaining allocation'})"
            for r in value["rows"])
    elif len(value["rows"]) > 1 and value["stop_after_first_hit"]:
        plan = f"{first} until first optimum -> {value['rows'][1]['n']} for remaining time (continues after optimum)"
    else:
        plan = f"{first} for the entire remaining allocation; continue collecting after optimum"
    title = "timed sequential search" if timed else "root coverage"
    lines = [f"Gemma4 SSSet {title} | {stamp}",
             f"Job {value['jobid']} | {value['status']} | owner {value['pid']} | heartbeat {value['heartbeat_age_seconds']:.0f}s ago",
             f"Plan: {plan}",
             f"Current n={value['current_n']} | ready {value['ready']}/{value['shards']} | failures {len(value['failures'])}",
             f"Search remaining {_duration(value['search_deadline']-value['checked_at'])} | cutoff {end}",
             "", f"{'n':>3} {'STATE':<8} {'SIZE old->now/opt':<18} {'DISTINCT SETS old->now':<25} {'NEW':>13}"]
    for row in value["rows"]:
        sizes = f"{row['baseline_size']}->{row['size']}/{row['target_size']}"
        sets = f"{row['baseline_sets']:,}->{row['distinct_sets']:,}"
        added = row["new_distinct_sets"]
        delta = "?" if added is None else f"BEST {added:,}" if row["change"] == "NEW BEST" else f"+{added:,}"
        lines.append(f"{row['n']:>3} {row['status']:<8} {sizes:<18} {sets:<25} {delta:>13}")
        if timed:
            window = row["window"]
            if window:
                start, finish = window["start_epoch"], window["end_epoch"]
                elapsed = min(max(value["checked_at"]-start, 0), finish-start)
                end_stamp = datetime.fromtimestamp(finish).astimezone().strftime("%m-%d %H:%M:%S %z")
                lines.append(f"    Window {_duration(elapsed)}/{_duration(finish-start)} | "
                             f"remaining {_duration(finish-value['checked_at'])} | ends {end_stamp}")
            else:
                budget = _duration(row["budget_seconds"]) if row["budget_seconds"] is not None else "all remaining search time"
                origin = "external" if external else "updated"
                lines.append(f"    Planned budget {budget}; seeds from {origin} n={row['source_n']} best sets")
        seed_pool = row.get("seed_pool")
        if seed_pool and seed_pool.get("seed_policy") == "external_records_v1":
            sizes = ", ".join(f"size{k}: {v:,}" for k, v in sorted(seed_pool["root_size_counts"].items(), key=lambda p: int(p[0])))
            lines.append(f"    Roots: {sum(seed_pool['root_size_counts'].values()):,} augmented from "
                         f"{seed_pool['source_sets']:,} external n={seed_pool['source_n']} sets ({sizes})")
        stats = row["stats"]
        if stats:
            counts, total = stats["counts"], stats["roots_total"]
            lines.append(f"    Pass {stats['pass_id']}: {counts['done']:,}/{total:,} completed "
                         f"({100*counts['done']/total:.1f}%) | assigned {row['claimed_this_pass']:,} | "
                         f"in-flight {counts['running']:,} | partial {counts['interrupted']:,} | unassigned {counts['pending']:,}")
            lines.append(f"    Unique roots ever {row['unique_roots_ever']:,}/{total:,} | "
                         f"all-pass attempts {stats['total_claimed']:,} | completed {stats['total_completed']:,} | "
                         f"partial {stats['total_interrupted']:,} | session tokens {row['tokens']:,}")
        else:
            condition = ("the previous window completes" if external else
                         "its predecessor window completes and results merge" if timed else f"{first} succeeds")
            lines.append(f"    Pool from n={row['source_n']} is prepared after {condition}.")
    lines += ["", f"Distinct roots are shared across all {value['shards']} GPUs; completed roots do not repeat within a pass.",
              "A new pass starts only after the previous pass has no pending or running roots; seeds change.",
              "Explicit continuation retries preserve prior partial attempts and use new sampling seeds.",
              "Distinct best sets include seeds/search results and are deduplicated across workers.",
              f"HF generation {value['published_generation']} / local {value['generation']} (periodic publication)."]
    if timed:
        lines.insert(-1, "Fixed stages run their full budgets even after an optimum; models remain loaded across stages.")
    return "\n".join(lines)
