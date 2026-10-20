import itertools
import json
import math
import os
import random
import signal
import sqlite3
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from extremal.constructions import equiangular
from extremal.exact import angle

from disk_census import run, unpack
from fast_geometry import canonical_child_key, extensions
from geometry import seidel_extensions, seidel_key
from pools import collect, make_pool, prepare, products_exact, write_graph


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "native/build/clique_solver"


@pytest.fixture(autouse=True)
def require_native():
    if not BINARY.exists() or not (ROOT / "native/build/libseidel.so").exists():
        pytest.skip("build solvers/native first")


def invoke(graph, out, *options, check=True):
    result = subprocess.run([str(BINARY), "--graph", str(graph), "--out", str(out), *map(str, options)],
                            capture_output=True, text=True, check=check)
    if not check:
        return result
    state = json.loads((out / "status.json").read_text())
    rows = [tuple(json.loads(line)["ids"]) for line in (out / "cliques.jsonl").read_text().splitlines()]
    return state, rows


def random_graph(n, rng):
    adjacency = [0]*n
    for i in range(n):
        for j in range(i):
            if rng.random() < 0.72:
                adjacency[i] |= 1 << j
                adjacency[j] |= 1 << i
    return adjacency


def brute(adjacency):
    return [ids for size in range(1, len(adjacency)+1)
            for ids in itertools.combinations(range(len(adjacency)), size)
            if all(adjacency[i] >> j & 1 for i, j in itertools.combinations(ids, 2))]


def test_native_maximum_targets_and_shards_against_exhaustive_subsets(tmp_path):
    rng = random.Random(382)
    for n in range(1, 10):
        adjacency = random_graph(n, rng)
        graph = tmp_path / f"g{n}.bin"
        write_graph(graph, adjacency)
        feasible = brute(adjacency)
        optimum = max(map(len, feasible))
        state, _ = invoke(graph, tmp_path / f"max{n}", "--mode", "maximum")
        assert state["complete"] and state["best_size"] == optimum
        for target in {1, max(1, optimum-1), optimum, optimum+1}:
            expected = {ids for ids in feasible if len(ids) == target}
            result = []
            for shard in range(3):
                state, rows = invoke(graph, tmp_path / f"t{n}_{target}_{shard}",
                                     "--target", target, "--shard", shard, "--shards", 3)
                assert state["complete"]
                assert all(max(row) % 3 == shard for row in rows)
                result.extend(rows)
            assert len(result) == len(set(result))
            assert set(result) == expected


def test_native_resume_replays_stack_and_truncates_uncommitted_output(tmp_path):
    adjacency = random_graph(11, random.Random(151))
    graph = tmp_path / "graph.bin"
    write_graph(graph, adjacency)
    for mode, target in (("target", 3), ("maximum", 1)):
        reference = tmp_path / f"full_{mode}"
        expected, _ = invoke(graph, reference, "--mode", mode, "--target", target)
        output = tmp_path / f"resumed_{mode}"
        state, _ = invoke(graph, output, "--mode", mode, "--target", target, "--nodes", 11)
        assert not state["complete"]
        with (output / "cliques.jsonl").open("a") as handle:
            handle.write('{"uncommitted":"crash tail"}\n')
        for _ in range(200):
            state, _ = invoke(graph, output, "--mode", mode, "--target", target,
                              "--resume", "--nodes", 11)
            if state["complete"]:
                break
        assert state["complete"]
        assert state["nodes"] == expected["nodes"]
        assert (output / "cliques.jsonl").read_bytes() == (reference / "cliques.jsonl").read_bytes()
        changed = list(adjacency)
        changed[0] ^= 1 << 1
        changed[1] ^= 1 << 0
        write_graph(graph, changed)
        failed = invoke(graph, output, "--mode", mode, "--target", target, "--resume", check=False)
        assert failed.returncode != 0 and "graph differs" in failed.stderr
        write_graph(graph, adjacency)


def test_native_multiword_graph_and_invalid_warm_start(tmp_path):
    n = 130
    # A disjoint triangle and a complete bipartite graph span three uint64 words.
    adjacency = [0]*n
    for i, j in itertools.combinations(range(n), 2):
        if {i, j} <= {0, 64, 129} or (i not in (0, 64, 129) and j not in (0, 64, 129) and i%2 != j%2):
            adjacency[i] |= 1 << j
            adjacency[j] |= 1 << i
    graph = tmp_path / "graph.bin"
    write_graph(graph, adjacency)
    state, rows = invoke(graph, tmp_path / "enum", "--target", 3)
    assert state["complete"] and rows == [(0, 64, 129)]
    warm = tmp_path / "bad.txt"
    warm.write_text("0 1\n")
    failed = invoke(graph, tmp_path / "bad", "--mode", "maximum", "--warm", warm, check=False)
    assert failed.returncode != 0 and "warm clique" in failed.stderr


def test_native_schur_rows_equal_python_rational_and_quadratic_reference():
    for dimension, construction in ((3, 3), (4, 6), (6, 6), (7, 7)):
        problem, solution = equiangular(construction)
        alpha = angle(problem.alpha_spec)
        source = solution["seidel"]
        if dimension == 4:
            source = [row[:4] for row in source[:4]]
        for n in sorted({1, min(4, len(source)), min(8, len(source)), len(source)}):
            parent = [row[:n] for row in source[:n]]
            expected = {(tuple(child[-1][:-1]), rank) for child, rank in seidel_extensions(parent, alpha, dimension)}
            actual = {(tuple(child[-1][:-1]), rank) for child, rank in extensions(parent, alpha, dimension)}
            assert actual == expected


def test_canonical_parent_augmentation_preserves_published_seidel_classes():
    parents = [[[0]]]
    for n, count in enumerate((1, 2, 3, 7, 16, 54), 2):
        children = {}
        for parent in parents:
            for child, _ in extensions(parent, Fraction(1, 10), 8):
                key = canonical_child_key(child)
                if key is not None:
                    children.setdefault(key, child)
        assert len(children) == count
        parents = list(children.values())
        assert all(len(s) == n for s in parents)


def disk_options(out, **changes):
    result = dict(out=out, dimension=4, alpha="1/3", workers=1, batch=2,
                  max_order=28, resume=False, seconds=30, max_parents=0,
                  database_gib=1, free_gib=0, export_witnesses=64)
    result.update(changes)
    return SimpleNamespace(**result)


def test_transactional_frontier_resume_parallel_and_scope_guards(tmp_path):
    args = disk_options(tmp_path / "resume", max_parents=3)
    first = run(args)
    assert not first["search_enumeration_complete"]
    args.resume, args.max_parents, args.workers = True, 0, 2
    result = run(args)
    assert result["search_enumeration_complete"] and result["best_size"] == 6
    assert result["geometric_class_count"] == 1
    args.alpha = "1/4"
    with pytest.raises(ValueError, match="parameters"):
        run(args)
    free = disk_options(tmp_path / "classes", dimension=7, alpha="1/10", workers=2)
    complete = run(free)
    assert complete["enumeration_complete"] and complete["geometric_class_count"] == 54
    with sqlite3.connect(free.out / "frontier.sqlite") as db:
        levels = db.execute("SELECT level,COUNT(*) FROM states GROUP BY level").fetchall()
        assert levels == list(enumerate((1, 1, 2, 3, 7, 16, 54), 1))
        keys = {seidel_key(unpack(row[0], 7)) for row in db.execute("SELECT payload FROM states WHERE level=7")}
        assert len(keys) == 54


@pytest.mark.parametrize("d,family,size", [(3, "norm2", 12), (5, "norm2", 40),
                                             (4, "norm4", 24), (6, "e8_cut", 72),
                                             (7, "e8_cut", 126), (8, "e8_cut", 240)])
def test_enriched_pools_preserve_exact_norm_and_known_warm_clique(d, family, size):
    vectors, metric, ids = make_pool(d, family, 3)
    products, norm = products_exact(vectors, metric)
    assert len(vectors) > len(ids) and len(ids) == size
    assert all(2*int(products[i, j]) <= norm for i, j in itertools.combinations(ids, 2))
    assert len(set(vectors)) == len(vectors)


def test_pool_collection_uses_only_durable_prefix_and_exact_geometry(tmp_path):
    out = tmp_path / "pool"
    pool = prepare(out, 3, "norm2", 1)
    assert pool["candidate_count"] == 12
    state, _ = invoke(out / "graph.bin", out / "target_0", "--target", 12,
                      "--warm", out / "warm.txt")
    assert state["complete"]
    with (out / "target_0/cliques.jsonl").open("a") as handle:
        handle.write('{"uncommitted":"ignored"}\n')
    partial = collect(out, max_records=1000000, seconds=1e-9)
    assert not partial["classification_caught_up"] and not partial["enumeration_complete"]
    assert partial["classified_record_count"] == 0 and partial["raw_record_count"] == 1
    summary = collect(out)
    assert summary["best_size"] == 12 and summary["enumeration_complete"]
    assert summary["global_status"] == "globally_optimal"
    assert summary["witness_count"] == summary["raw_record_count"] == 1
    assert collect(out)["classified_record_count"] == 1


def test_native_sigkill_recovers_without_duplicate_or_missing_cliques(tmp_path):
    n, target = 20, 10
    graph = tmp_path / "complete.bin"
    write_graph(graph, [((1 << n)-1) ^ (1 << i) for i in range(n)])
    out = tmp_path / "killed"
    process = subprocess.Popen([str(BINARY), "--graph", str(graph), "--out", str(out),
                                "--target", str(target), "--checkpoint-seconds", "0.01"],
                               stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            path = out / "status.json"
            if path.exists():
                state = json.loads(path.read_text())
                if state["witness_count"] and not state["complete"]:
                    break
            if process.poll() is not None:
                pytest.fail("test search finished before an interruptible checkpoint")
            time.sleep(0.001)
        else:
            pytest.fail("no native checkpoint")
        process.kill()
        process.wait(timeout=5)
        state, rows = invoke(graph, out, "--target", target, "--resume")
        assert state["complete"] and len(rows) == math.comb(n, target)
        assert len(set(rows)) == len(rows)
        assert all(len(set(row)) == target and min(row) >= 0 and max(row) < n for row in rows)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_supervisor_owner_death_checkpoints_worker_and_resume_advances(tmp_path):
    config = tmp_path / "grid.json"
    config.write_text(json.dumps({"equiangular": [{"alpha": "1/20", "dimensions": [12]}]}))
    out = tmp_path / "run"
    command = [sys.executable, str(ROOT / "run_long.py"), "--config", str(config), "--out", str(out),
               "--hours", "1", "--slots", "1", "--slice-seconds", "2", "--free-gib", "0"]
    process, child = None, None
    try:
        for resume in (False, True):
            process = subprocess.Popen(command + (["--resume"] if resume else []),
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            deadline = time.monotonic()+15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(process.stderr.read().decode())
                path = out / "run.json"
                if path.exists():
                    state = json.loads(path.read_text())
                    status = out / "eq_d012_a1_20/status.json"
                    if state["pid"] == process.pid and state["active"] and status.exists():
                        progress = json.loads(status.read_text())
                        if progress["order"] >= (6 if resume else 5):
                            child = next(iter(state["active"].values()))
                            break
                time.sleep(0.02)
            else:
                pytest.fail("supervisor did not advance")
            if not resume:
                process.kill()  # SIGKILL: child must observe Linux parent-death signal.
            else:
                process.terminate()
            process.wait(timeout=10)
            deadline = time.monotonic()+10
            while time.monotonic() < deadline:
                status = out / "eq_d012_a1_20/status.json"
                if status.exists() and json.loads(status.read_text())["stop_reason"] == "signal":
                    break
                time.sleep(0.02)
            else:
                pytest.fail("owned worker did not checkpoint after owner exit")
            child = None
        state = json.loads((out / "run.json").read_text())
        assert state["reason"] == "signal" and not state["active"]
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
        if child is not None:
            try:
                os.kill(child, signal.SIGTERM)
            except ProcessLookupError:
                pass
