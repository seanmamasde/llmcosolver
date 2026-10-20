"""Export globally optimal/published-best witnesses separately from restricted optima."""

import argparse
import gzip
import json
from fractions import Fraction
from pathlib import Path

from geometry import gram_key, seidel_key
from census import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = json.loads((args.pilot / "status.json").read_text())["results"]
    output = {name: [] for name in ("kissing_number", "equiangular_lines")}
    geometry = {name: {} for name in output}
    tasks = {name: set() for name in output}
    filtered = {name: 0 for name in output}
    for case in cases:
        result = case.get("result")
        if case["returncode"] or not result or result["problem"] not in output:
            continue
        problem = result["problem"]
        with gzip.open(
            args.pilot / case["case"] / "witnesses.jsonl.gz", "rt"
        ) as handle:
            header = json.loads(next(handle))
            for line in handle:
                row = json.loads(line)
                if row["record"] != "witness":
                    continue
                if row["global_status"] not in (
                    "globally_optimal",
                    "matches_published_lower_bound",
                    "improves_published_lower_bound",
                ):
                    filtered[problem] += 1
                    continue
                solution = row["solution"]
                if problem == "equiangular_lines":
                    key = (
                        json.dumps(solution["alpha"], sort_keys=True),
                        seidel_key(solution["seidel"]),
                    )
                else:
                    key = gram_key([[Fraction(x) for x in r] for r in solution["gram"]])
                class_index = geometry[problem].setdefault(key, len(geometry[problem]))
                parameters = header["parameters"]
                task_key = (json.dumps(parameters, sort_keys=True), class_index)
                if task_key in tasks[problem]:
                    continue
                tasks[problem].add(task_key)
                output[problem].append(
                    {
                        "schema": "extremal.witness.v1",
                        "record": "witness",
                        "problem": problem,
                        "parameters": parameters,
                        "solution": solution,
                        "objective": row["objective"],
                        "rank": row["rank"],
                        "global_status": row["global_status"],
                        "geometry_class": class_index,
                        "enumeration_scope": header["search_scope"],
                        "search_parameters": header.get("search_parameters", {}),
                        "enumeration_complete": result["enumeration_complete"],
                        "global_reference": result["global_reference"],
                    }
                )
    summaries = {}
    for problem, rows in output.items():
        directory = args.out / problem
        directory.mkdir()
        with gzip.open(directory / "witnesses.jsonl.gz", "wt") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        summary = {
            "problem": problem,
            "witness_count": len(rows),
            "geometric_class_count_across_dimensions": len(geometry[problem]),
            "dimensions": sorted({row["parameters"]["dimension"] for row in rows}),
            "filtered_restricted_or_suboptimal_witnesses": filtered[problem],
            "global_enumeration_complete": None,
            "split_policy": "Choose an explicit low-dimensional training cutoff; geometric classes may repeat across dimensions.",
        }
        save_json(directory / "manifest.json", summary)
        summaries[problem] = summary
    save_json(args.out / "summary.json", summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
