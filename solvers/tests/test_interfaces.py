from fractions import Fraction

import pytest

from extremal.reference import Reference
from census import global_status, equiangular, read_json
from sample_kissing3 import samples
from test_solvers import options


def test_rigorous_upper_attainment_closes_previously_open_gap():
    reference = Reference(40, 44, "published_bounds", "test")
    assert global_status(44, reference) == "globally_optimal"
    assert global_status(41, reference) == "improves_published_lower_bound"
    assert global_status(40, reference) == "matches_published_lower_bound"
    with pytest.raises(ValueError):
        global_status(45, reference)


def test_exact_kissing_samples_are_genuinely_noncongruent():
    rows = list(samples(12, seed=3))
    signatures = set()
    for row in rows:
        gram = [[Fraction(x) for x in r] for r in row["solution"]["gram"]]
        assert row["objective"] == 12 and row["global_status"] == "globally_optimal"
        signature = tuple(sorted(gram[i][j] for i in range(12) for j in range(i)))
        assert max(signature) < Fraction(1, 2)
        signatures.add(signature)
    assert len(signatures) == len(rows)


def test_seidel_export_cap_does_not_claim_complete_output(tmp_path):
    args = options(tmp_path / "case", dimension=6, alpha="1/5")
    args.max_witnesses = 1
    equiangular(args)
    result = read_json(args.out / "summary.json")
    assert result["search_enumeration_complete"]
    assert result["geometric_class_count"] == 2 and result["witness_count"] == 1
    assert not result["enumeration_complete"] and result["output_capped"]


@pytest.mark.parametrize(
    "n,solutions", [(2, [[1.9, 2.9]]), (2.5, [[1, 2]]), (212, []), (2, [])]
)
def test_import_rejects_coercion_and_empty_optimality(
    tmp_path, monkeypatch, n, solutions
):
    import sys
    import pyarrow as pa
    import pyarrow.parquet as pq
    from import_salem import main

    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([{"n": n, "solutions": solutions}]), path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["import_salem", "--parquet", str(path), "--out", str(tmp_path / "out")],
    )
    with pytest.raises(ValueError):
        main()
