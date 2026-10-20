"""Convert the existing Salem witness table to the common streaming format."""

import argparse
import gzip
import json
from pathlib import Path
from numbers import Integral

import pyarrow.parquet as pq
from extremal import get_problem

from census import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    total = 0
    summaries = []
    for entry in pq.read_table(args.parquet).to_pylist():
        if isinstance(entry["n"], bool) or not isinstance(entry["n"], Integral):
            raise ValueError("n must be an integer")
        n = int(entry["n"])
        problem = get_problem("salem_spencer", n=n)
        if problem.optimal is None or not entry["solutions"]:
            raise ValueError(
                "an optimal witness table requires a known optimum and nonempty witnesses"
            )
        if any(
            isinstance(x, bool) or not isinstance(x, Integral)
            for s in entry["solutions"]
            for x in s
        ):
            raise ValueError("witness elements must be integers")
        solutions = sorted({tuple(map(int, s)) for s in entry["solutions"]})
        if any(not problem.verify(s) or len(s) != problem.optimal for s in solutions):
            raise ValueError(f"invalid globally optimal witness at n={n}")
        with gzip.open(args.out / f"n_{n:03d}.jsonl.gz", "wt") as handle:
            header = {
                "record": "instance",
                "schema": "extremal.witness.v1",
                "problem": "salem_spencer",
                "parameters": {"n": n},
                "search_scope": "global",
                "equivalence": "labelled_integer_sets",
            }
            handle.write(json.dumps(header) + "\n")
            for solution in solutions:
                handle.write(
                    json.dumps(
                        {
                            "record": "witness",
                            "objective": len(solution),
                            "solution": solution,
                            "global_status": "globally_optimal",
                        }
                    )
                    + "\n"
                )
            summary = {
                "record": "summary",
                "n": n,
                "optimal_size": problem.optimal,
                "optimality_proven": True,
                "witness_count": len(solutions),
                "reflection_classes": len(
                    {min(s, tuple(sorted(n + 1 - x for x in s))) for s in solutions}
                ),
                "enumeration_complete": None,
                "completeness_note": "Imported corpus; this conversion verifies witnesses, not exhaustive coverage.",
            }
            handle.write(json.dumps(summary) + "\n")
        total += len(solutions)
        summaries.append(summary)
    result = {
        "instances": len(summaries),
        "witness_count": total,
        "instances_detail": summaries,
    }
    save_json(args.out / "summary.json", result)
    print(json.dumps({"instances": len(summaries), "witness_count": total}))


if __name__ == "__main__":
    main()
