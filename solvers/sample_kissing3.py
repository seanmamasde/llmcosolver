"""Exact globally optimal K(3) samples from a rational icosahedral neighborhood."""

import argparse
import gzip
import json
from fractions import Fraction
from math import sqrt
from pathlib import Path
from random import Random

from extremal import get_problem


def samples(count, seed=17, denominator=1024, jitter=3):
    if count < 1 or denominator < 1 or jitter < 0:
        raise ValueError("invalid sampling configuration")
    phi = (1 + sqrt(5)) / 2
    norm = sqrt(1 + phi * phi)
    centers = []
    for a in (-1, 1):
        for b in (-1, 1):
            centers.extend(
                [
                    (0, a / norm, b * phi / norm),
                    (a / norm, b * phi / norm, 0),
                    (b * phi / norm, 0, a / norm),
                ]
            )
    problem = get_problem("kissing_number", dimension=3)
    rng, seen = Random(seed), set()
    for _ in range(max(100, count * 100)):
        vectors = []
        for x, y, z in centers:
            # Floats propose nearby rational parameters; certification is exact.
            u = Fraction(
                round(denominator * x / (1 + z)) + rng.randint(-jitter, jitter),
                denominator,
            )
            v = Fraction(
                round(denominator * y / (1 + z)) + rng.randint(-jitter, jitter),
                denominator,
            )
            divisor = 1 + u * u + v * v
            vectors.append(
                (2 * u / divisor, 2 * v / divisor, (1 - u * u - v * v) / divisor)
            )
        gram = [[sum(a * b for a, b in zip(x, y)) for y in vectors] for x in vectors]
        signature = tuple(sorted(gram[i][j] for i in range(12) for j in range(i)))
        if signature in seen or max(signature) >= Fraction(1, 2):
            continue
        solution = {"gram": [[str(x) for x in row] for row in gram]}
        if not problem.verify(solution):
            continue
        seen.add(signature)
        yield {
            "schema": "extremal.witness.v1",
            "record": "witness",
            "problem": "kissing_number",
            "parameters": {"dimension": 3},
            "solution": solution,
            "objective": 12,
            "rank": 3,
            "global_status": "globally_optimal",
            "global_reference": problem.reference.as_dict(),
            "geometry_class": f"sampled_k3_{seed}_{len(seen) - 1}",
            "enumeration_scope": "sampled_rational_icosahedral_neighborhood",
            "enumeration_complete": False,
            "sampling": {"seed": seed, "denominator": denominator, "jitter": jitter},
        }
        if len(seen) == count:
            return
    raise RuntimeError("not enough distinct valid samples within the proposal budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as handle:
        for row in samples(args.count, args.seed):
            handle.write(json.dumps(row) + "\n")
    temporary.replace(args.out)
    print(
        json.dumps(
            {
                "witnesses": args.count,
                "dimension": 3,
                "objective": 12,
                "exact": True,
                "pairwise_noncongruent": True,
                "coverage": "sampled continuous family; not exhaustive",
            }
        )
    )


if __name__ == "__main__":
    main()
