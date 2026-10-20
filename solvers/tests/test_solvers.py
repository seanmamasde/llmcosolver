import itertools
import json
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from extremal.constructions import equiangular
from extremal.exact import angle, psd_rank
from clique import CliqueSolver
from geometry import gram_key, seidel_extensions, seidel_gram, seidel_key
from census import equiangular as census, read_json, kissing_census


def test_clique_optimum_and_all_ties_against_brute_force():
    rng = random.Random(14)
    for n in range(1, 10):
        for _ in range(8):
            adjacent = [0] * n
            for i in range(n):
                for j in range(i):
                    if rng.random() < 0.6:
                        adjacent[i] |= 1 << j
                        adjacent[j] |= 1 << i
            feasible = [
                tuple(i for i in range(n) if mask >> i & 1)
                for mask in range(1 << n)
                if all(
                    adjacent[i] >> j & 1
                    for i in range(n)
                    for j in range(i)
                    if mask >> i & 1 and mask >> j & 1
                )
            ]
            size = max(map(len, feasible))
            expected = {x for x in feasible if len(x) == size}
            engine = CliqueSolver(adjacent)
            assert len(engine.maximum()) == size
            assert {tuple(x) for x in engine.enumerate(size)} == expected


def test_published_seidel_class_counts_and_switching_invariance():
    expected = [1, 1, 2, 3, 7, 16]
    rng = random.Random(33)
    for n in range(1, 7):
        keys = set()
        for values in itertools.product((-1, 1), repeat=(n - 1) * (n - 2) // 2):
            s = [[0 if i == j else 1 for j in range(n)] for i in range(n)]
            for (i, j), value in zip(itertools.combinations(range(1, n), 2), values):
                s[i][j] = s[j][i] = value
            key = seidel_key(s)
            keys.add(key)
            if len(keys) < 10:
                order = list(range(n))
                rng.shuffle(order)
                signs = [rng.choice((-1, 1)) for _ in range(n)]
                changed = [
                    [s[order[i]][order[j]] * signs[i] * signs[j] for j in range(n)]
                    for i in range(n)
                ]
                assert seidel_key(changed) == key
        assert len(keys) == expected[n - 1]


@pytest.mark.parametrize(
    "dimension,construction,sizes", [(3, 3, [1, 2, 4, 6]), (4, 6, [1, 2, 4])]
)
def test_basis_extensions_equal_exhaustive_full_rows(dimension, construction, sizes):
    problem, known = equiangular(construction)
    alpha = angle(problem.alpha_spec)
    for n in sizes:
        parent = [row[:n] for row in known["seidel"][:n]]
        expected = set()
        for signs in itertools.product((-1, 1), repeat=n - 1):
            row = [1, *signs]
            child = [r + [s] for r, s in zip(parent, row)] + [row + [0]]
            rank = psd_rank(seidel_gram(child, alpha))
            if rank is not None and rank <= dimension:
                expected.add(tuple(row))
        actual = set()
        for child, rank in seidel_extensions(parent, alpha, dimension):
            actual.add(tuple(child[-1][:-1]))
            assert rank == psd_rank(seidel_gram(child, alpha))
        assert actual == expected


def test_kissing_canonicalization_does_not_switch_points():
    from fractions import Fraction as F

    a = [[F(1), F(1, 2)], [F(1, 2), F(1)]]
    b = [[F(1), F(-1, 2)], [F(-1, 2), F(1)]]
    assert gram_key(a) != gram_key(b)
    gram = [[F(1), F(1, 2), F(-1, 2)], [F(1, 2), F(1), F(0)], [F(-1, 2), F(0), F(1)]]
    order = [2, 0, 1]
    assert gram_key(gram) == gram_key([[gram[i][j] for j in order] for i in order])


def test_layered_gram_encoding_matches_exhaustive_permutation_classes():
    from fractions import Fraction as F

    pairs = list(itertools.combinations(range(4), 2))
    classes = {}
    expected = set()
    for values in itertools.product((F(-1, 2), F(0), F(1, 2)), repeat=len(pairs)):
        gram = [[F(int(i == j)) for j in range(4)] for i in range(4)]
        for (i, j), value in zip(pairs, values):
            gram[i][j] = gram[j][i] = value
        brute = min(
            tuple(gram[p[i]][p[j]] for i, j in pairs)
            for p in itertools.permutations(range(4))
        )
        key = gram_key(gram)
        assert classes.setdefault(key, brute) == brute
        expected.add(brute)
    assert len(classes) == len(expected)


def options(out, **kwargs):
    out.mkdir()
    return SimpleNamespace(
        out=out,
        seconds=60,
        max_order=28,
        max_states=100000,
        resume=False,
        max_nodes=0,
        max_witnesses=100000,
        max_candidates=2000,
        **kwargs,
    )


@pytest.mark.parametrize(
    "d,alpha,size", [(2, "1/2", 3), (3, "1/sqrt(5)", 6), (4, "1/3", 6)]
)
def test_small_exact_census(tmp_path, d, alpha, size):
    args = options(tmp_path / "case", dimension=d, alpha=alpha)
    census(args)
    result = read_json(args.out / "summary.json")
    assert result["enumeration_complete"] and result["instance_optimal_size"] == size
    assert result["global_status"] == "globally_optimal"


def test_state_limit_is_partial_and_resume_recovers(tmp_path):
    args = options(tmp_path / "case", dimension=4, alpha="1/3")
    args.max_states = 1
    census(args)
    assert not read_json(args.out / "summary.json")["enumeration_complete"]
    args.max_states = 100000
    args.resume = True
    census(args)
    assert read_json(args.out / "summary.json")["enumeration_complete"]


def test_norm4_pool_keeps_axis_norms_and_complete_24_point_witness(tmp_path):
    args = options(tmp_path / "case", dimension=4, pool="norm4")
    kissing_census(args)
    result = read_json(args.out / "summary.json")
    assert result["enumeration_complete"] and result["best_size"] == 24
    assert result["witness_count"] == result["geometric_class_count"] == 1
    assert result["global_status"] == "globally_optimal"


def native(*args):
    binary = Path(__file__).resolve().parents[1] / "salem_spencer/build/solver"
    if not binary.exists():
        pytest.skip("build the C++ solver first")
    output = subprocess.check_output([str(binary), *map(str, args)], text=True)
    return [json.loads(line) for line in output.splitlines()]


def test_native_all_labelled_sets_and_one_mode():
    for n in range(1, 13):
        feasible = [
            tuple(i + 1 for i in range(n) if mask >> i & 1)
            for mask in range(1 << n)
            if all(
                not (mask >> (a - 1) & mask >> (b - 1) & mask >> (2 * b - a - 1) & 1)
                for a in range(1, n)
                for b in range(a + 1, n + 1)
                if 2 * b - a <= n
            )
        ]
        size = max(map(len, feasible))
        expected = {x for x in feasible if len(x) == size}
        result = native("--n", n, "--verify", "--quiet")
        assert {
            tuple(r["solution"]) for r in result if r["record"] == "witness"
        } == expected
        assert result[-1]["enumeration_complete"] and result[-1]["optimal_size"] == size
        one = native("--n", n, "--mode", "one")
        assert len([r for r in one if r["record"] == "witness"]) == 1
        assert one[-1]["optimality_proven"]


def test_native_limit_and_reflection_scope():
    limited = native("--n", 9, "--limit", 1, "--threads", 2)
    assert limited[-1]["optimality_proven"] and not limited[-1]["enumeration_complete"]
    assert limited[-1]["witness_count"] == 1
    assert limited[-1]["stop_reason"] == "solution_limit"
    reflected = native("--n", 9, "--symmetry", "reflection")
    assert reflected[-1]["witness_count"] == 2


def test_native_count_timeout_does_not_invent_an_optimal_count():
    result = native("--n", 180, "--mode", "count", "--seconds", "0.000001")
    assert not any(r["record"] == "witness" for r in result)
    assert not result[-1]["optimality_proven"]
    assert not result[-1]["enumeration_complete"]
    assert result[-1]["optimal_size"] is None
    assert result[-1]["witness_count"] == 0
