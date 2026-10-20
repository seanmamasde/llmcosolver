import gzip
import itertools
import json
import os
import random
import sqlite3
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from extremal import get_problem, load_witnesses
from extremal.constructions import equiangular

from census import read_json, save_json
from fast_geometry import extensions, sampled_reference
from geometry import seidel_extensions
from merge_collection import Archive, merge
from disk_census import run as run_census
from pools import collect, prepare, products_exact, write_graph
from seed_search import hyperplane_cuts, run_lines
from warm_start import block_candidate_ids, block_system, fill_blocks, initial_blocks, refresh_warm, validate_ids
from run_continuous import apply_control

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "native/build/clique_solver"


def test_operator_pause_stops_only_eql_jobs_and_retains_kissing_work(tmp_path):
    class Process:
        stopped = False

        def poll(self):
            return None

        def terminate(self):
            self.stopped = True

    line, kissing = Process(), Process()
    state = {"jobs": {
        "eq": {"spec": {"kind": "equiangular"}, "state": "running"},
        "seed": {"spec": {"kind": "lines"}, "state": "pending"},
        "kn": {"spec": {"kind": "maximum"}, "state": "running"},
        "merge": {"spec": {"kind": "merge"}, "state": "pending"},
    }}
    active = {"eq": (line, None, 0), "kn": (kissing, None, 0)}
    save_json(tmp_path / "control.json", {"paused_kinds": ["equiangular", "lines"]})
    apply_control(tmp_path, state, active)
    assert line.stopped and not kissing.stopped
    assert state["jobs"]["eq"]["pause_requested"]
    assert state["jobs"]["seed"]["state"] == "paused"
    assert state["jobs"]["merge"]["state"] == "pending"
    save_json(tmp_path / "control.json", {"paused_kinds": []})
    apply_control(tmp_path, state, active)
    assert state["jobs"]["seed"]["state"] == "pending"


def native(graph, out, *args):
    subprocess.run([str(BINARY), "--graph", str(graph), "--out", str(out), *map(str, args)],
                   check=True, stdout=subprocess.DEVNULL)
    return read_json(out / "status.json")


def test_stronger_warm_preserves_v1_checkpoint_and_saved_graph(tmp_path):
    out = tmp_path / "d7"
    pool = prepare(out, 7, "norm4", 1)
    graph = (out / "graph.bin").read_bytes()
    first = native(out / "graph.bin", out / "maximum", "--mode", "maximum", "--target", 106,
                   "--warm", out / "warm.txt", "--nodes", 2)
    assert first["best_size"] < 126 and not first["complete"]
    prefix = (out / "maximum/cliques.jsonl").read_bytes()
    pool = refresh_warm(out)
    assert len(pool["warm_ids"]) == 126 and (out / "graph.bin").read_bytes() == graph
    validate_ids(pool, pool["warm_ids"])
    second = native(out / "graph.bin", out / "maximum", "--mode", "maximum", "--target", 106,
                    "--warm", out / "warm.txt", "--nodes", 2, "--resume")
    assert second["best_size"] == 126 and second["nodes"] >= first["nodes"]
    assert (out / "maximum/cliques.jsonl").read_bytes().startswith(prefix)
    rows = [json.loads(s) for s in (out / "maximum/cliques.jsonl").read_text().splitlines()]
    assert sum(len(r["ids"]) == 126 for r in rows) == 1


@pytest.mark.parametrize("dimension,expected", [(5, 26), (6, 60), (7, 126), (8, 240), (9, 242)])
def test_block_warm_is_exact_and_repair_preserves_support_certificate(tmp_path, dimension, expected):
    pool = prepare(tmp_path / str(dimension), dimension, "norm4", 1)
    supports, masks = block_system(dimension)
    selected = initial_blocks(dimension, supports, masks)
    ids = block_candidate_ids(pool, supports, selected)
    assert len(ids) == expected
    validate_ids(pool, ids)
    rng = random.Random(730)
    for _ in range(8):
        order = list(range(len(masks)))
        rng.shuffle(order)
        selected = fill_blocks(rng.sample(selected, len(selected)//2), masks, order)
        validate_ids(pool, block_candidate_ids(pool, supports, selected))


def extension_set(rows):
    return {(tuple(child[-1][:-1]), rank) for child, rank in rows}


def test_sampled_extensions_match_full_space_and_exact_large_coefficient_fallback():
    _, source = equiangular(6)
    parent = [row[:6] for row in source["seidel"][:6]]
    expected = extension_set(seidel_extensions(parent, Fraction(1, 3), 7))
    assert extension_set(extensions(parent, Fraction(1, 3), 7, samples=10000, seed=819)) == expected
    sample = extension_set(extensions(parent, Fraction(1, 3), 7, samples=5, seed=119))
    assert sample <= expected
    assert sample == extension_set(sampled_reference(parent, Fraction(1, 3), 7, 5, 119))
    alpha = Fraction(1, 2**65+1)
    tiny = [[0, -1], [-1, 0]]
    assert extension_set(extensions(tiny, alpha, 3, samples=2, seed=73)) == extension_set(seidel_extensions(tiny, alpha, 3))


def test_sampled_native_handles_rank_above_old_twenty_limit():
    parent = [[0 if i == j else -1 for j in range(21)] for i in range(21)]
    rows = list(extensions(parent, Fraction(1, 100), 22, samples=32, seed=131))
    assert len(rows) == len(extension_set(rows)) == 32
    problem = get_problem("equiangular_lines", dimension=22, alpha="1/100")
    assert all(rank == 22 and problem.verify({"seidel": child, "alpha": "1/100"}) for child, rank in rows)


def test_existing_golden_hyperplane_cut_yields_verified_higher_dimension_seed():
    _, golden = equiangular(23)
    children = list(hyperplane_cuts(golden["seidel"], [(0, 1)]))
    best = max(children, key=len)
    assert sorted(map(len, children)) == [112, 162]
    assert get_problem("equiangular_lines", dimension=22).verify({"seidel": best, "alpha": "1/5"})


def test_classifier_retains_skipped_stream_and_can_classify_it_later(tmp_path):
    prepare(tmp_path, 3, "norm2", 1)
    native(tmp_path / "graph.bin", tmp_path / "small", "--target", 2, "--warm", tmp_path / "warm.txt")
    native(tmp_path / "graph.bin", tmp_path / "best", "--target", 12, "--warm", tmp_path / "warm.txt")
    before = (tmp_path / "small/cliques.jsonl").read_bytes()
    summary = collect(tmp_path, max_records=1000, minimum_target=12)
    assert summary["classification_caught_up"] and not summary["all_raw_classification_caught_up"]
    assert summary["classified_record_count"] == 1 and summary["target_size"] == 12
    assert (tmp_path / "small/cliques.jsonl").read_bytes() == before
    with sqlite3.connect(tmp_path / "classes.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM cursors WHERE file LIKE 'small/%'").fetchone()[0] == 0
    summary = collect(tmp_path, max_records=1000)
    assert summary["all_raw_classification_caught_up"]
    assert summary["classified_record_count"] == summary["raw_record_count"]


def test_archive_deduplicates_isometries_retains_provenance_and_exports_only_best(tmp_path):
    archive = Archive(tmp_path / "joined")
    _, solution = equiangular(3)
    for d in (3, 4):
        row = {"problem": "equiangular_lines", "parameters": {"dimension": d}, "solution": solution}
        archive.add(row, "source_a")
        switched = [[s*(-1 if i == 0 else 1)*(-1 if j == 0 else 1) for j, s in enumerate(r)]
                    for i, r in enumerate(solution["seidel"])]
        archive.add({**row, "solution": {"seidel": switched, "alpha": solution["alpha"]}}, "source_b")
    archive.add({"problem": "equiangular_lines", "parameters": {"dimension": 3},
                 "solution": {"alpha": "1/3", "seidel": [[0 if i == j else -1 for j in range(4)] for i in range(4)]}}, "tetrahedron")
    pool = prepare(tmp_path / "pool", 3, "norm2", 1)
    for n in (6, 12, 12):
        p, norm = products_exact(pool["vectors"][:n], pool["metric_diagonal"])
        archive.add({"problem": "kissing_number", "parameters": {"dimension": 3},
                     "solution": {"gram": [[str(Fraction(int(x), norm)) for x in r] for r in p]}}, "pool")
    summary = archive.export()
    assert summary["best_known"]["witness_count"] == 3
    assert summary["fixed_angle_best"]["by_dimension"]["equiangular_lines/3"]["sizes"] == {"4": 1, "6": 1}
    assert summary["fixed_angle_best"]["by_dimension"]["equiangular_lines/3"]["size"] == 6
    assert archive.export() == summary
    lines = list(load_witnesses("equiangular_lines", archive.out / "equiangular_lines", verify=True))
    assert len(lines) == 2 and len({r["geometry_class"] for r in lines}) == 1
    with gzip.open(archive.out / "best_known.jsonl.gz", "rt") as handle:
        rows = [json.loads(line) for line in handle]
    assert all(r["sources"] == ["source_a", "source_b"] for r in rows if r["problem"] == "equiangular_lines")
    assert list(load_witnesses("kissing_number", archive.out / "kissing_number", verify=True))[0]["objective"] == 12
    archive.close()


def test_classifier_sigterm_commits_cursor_and_leaves_readable_database(tmp_path):
    prepare(tmp_path, 4, "norm2", 1)
    native(tmp_path / "graph.bin", tmp_path / "target", "--target", 6, "--output-bytes", 1000000)
    process = subprocess.Popen([sys.executable, str(ROOT / "pools.py"), "--out", str(tmp_path),
                                "--records", "1000000", "--seconds", "60"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic()+15
        while time.monotonic() < deadline:
            if (tmp_path / "classes.sqlite-wal").exists():
                with sqlite3.connect(f"file:{tmp_path / 'classes.sqlite'}?mode=ro", uri=True) as db:
                    try:
                        count = db.execute("SELECT COALESCE(SUM(count),0) FROM cursors").fetchone()[0]
                    except sqlite3.OperationalError:
                        count = 0
                if count >= 128:
                    break
            time.sleep(.01)
        else:
            pytest.fail("classifier did not publish a durable cursor")
        process.terminate()
        process.wait(timeout=15)
        assert process.returncode == 0, process.stderr.read().decode()
        summary = read_json(tmp_path / "summary.json")
        assert 128 <= summary["classified_record_count"] < summary["raw_record_count"]
        with sqlite3.connect(f"file:{tmp_path / 'classes.sqlite'}?mode=ro", uri=True) as db:
            assert db.execute("SELECT SUM(count) FROM cursors").fetchone()[0] == summary["classified_record_count"]
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)


def test_seeded_repair_resumes_rng_and_bounded_reservoir(tmp_path):
    seeds = tmp_path / "seeds.json"
    save_json(seeds, {"rows": [{"parameters": {"dimension": 3},
                               "solution": {"alpha": "1/3", "seidel": [[0 if i == j else -1 for j in range(4)] for i in range(4)]}}]})
    out = tmp_path / "search"
    out.mkdir()
    args = SimpleNamespace(out=out, seeds=seeds, archive=None, dimension=4, alpha="1/3", seed=123,
                           samples=32, capacity=3, seconds=60, iterations=5, stopped=lambda: False)
    run_lines(args)
    first = read_json(out / "state.json")
    run_lines(args)
    second = read_json(out / "state.json")
    assert first["iterations"] == 5 and second["iterations"] == 10 and first["rng"] != second["rng"]
    assert read_json(out / "summary.json")["reservoir_count"] <= 3
    assert not read_json(out / "summary.json")["enumeration_complete"]
    assert list(load_witnesses("equiangular_lines", out / "witnesses.jsonl.gz", verify=True))


def test_join_imports_complete_database_beyond_sixty_four_preview_limit(tmp_path):
    source = tmp_path / "source"
    args = SimpleNamespace(out=source / "eq_d008_a1_12", dimension=8, alpha="1/12", workers=1, batch=4,
                           max_order=8, resume=False, seconds=60, max_parents=0,
                           database_gib=1, free_gib=0, export_witnesses=64)
    summary = run_census(args)
    assert summary["search_enumeration_complete"] and summary["geometric_class_count"] == 243
    assert len(list(load_witnesses("equiangular_lines", args.out / "witnesses.jsonl.gz"))) == 64
    joined = tmp_path / "joined"
    result = merge(joined, [source])
    assert result["fixed_angle_best"]["witness_count"] == 243
    assert merge(joined, [source]) == result
    assert len(list(load_witnesses("equiangular_lines", joined / "equiangular_lines", verify=True))) == 243


def test_continuous_owner_uses_legacy_records_has_no_deadline_and_finally_joins(tmp_path):
    old_config, new_config = tmp_path / "old.json", tmp_path / "new.json"
    save_json(old_config, {"kissing": [{"dimension": 3, "pool": "norm2", "copies": 1, "target": 12, "shards": 1}]})
    save_json(new_config, {"kissing_new": [], "equiangular_search": [{"alpha": "1/3", "dimensions": [4]}],
                          "golden_seeds": False, "samples_per_extension": 32, "reservoir_capacity": 3})
    old, out = tmp_path / "old", tmp_path / "new"
    subprocess.run([sys.executable, str(ROOT / "run_long.py"), "--config", str(old_config), "--out", str(old),
                    "--slots", "2", "--slice-seconds", ".1", "--free-gib", "0"], check=True, capture_output=True, timeout=40)
    raw = (old / "kn_d003_norm2_c1/target_0/cliques.jsonl").read_bytes()
    command = [sys.executable, str(ROOT / "run_continuous.py"), "--config", str(new_config), "--out", str(out),
               "--source", str(old), "--slots", "2", "--slice-seconds", ".15", "--merge-seconds", "1",
               "--free-gib", "0", "--memory-free-gib", "0"]
    process = None
    try:
        for resume in (False, True):
            process = subprocess.Popen(command+(["--resume"] if resume else []), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            deadline = time.monotonic()+60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(process.stderr.read().decode())
                path = out / "run.json"
                if path.exists():
                    state = read_json(path)
                    if state["pid"] == process.pid and any(j["pulses"] for j in state["jobs"].values()) and (out / "joined/summary.json").exists():
                        break
                time.sleep(.03)
            else:
                pytest.fail("continuous owner did not execute and join real searches")
            assert state["deadline"] is None
            process.terminate()
            process.wait(timeout=30)
            assert process.returncode == 0, process.stderr.read().decode()
            final = read_json(out / "run.json")
            assert final["reason"] == "signal" and not final["active"] and final["final_merge_returncode"] == 0
            assert (old / "kn_d003_norm2_c1/target_0/cliques.jsonl").read_bytes() == raw
        assert len(read_json(out / "run.json")["sessions"]) == 2
        assert list(load_witnesses("kissing_number", out / "joined/kissing_number", verify=True))[0]["objective"] == 12
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)
