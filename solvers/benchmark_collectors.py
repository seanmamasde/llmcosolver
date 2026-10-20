"""Compare exact native kernels with the existing Python reference algorithms."""

import argparse
import json
import random
import subprocess
import time
from fractions import Fraction
from pathlib import Path

from census import read_json, save_json
from clique import CliqueSolver, Stopped
from fast_geometry import extensions
from geometry import seidel_extensions
from pools import write_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clique-size", type=int, default=100)
    parser.add_argument("--density", type=float, default=0.7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    parent = [[int(i != j) for j in range(12)] for i in range(12)]
    results, expected = {}, None
    for name, generate in (("python", seidel_extensions), ("native", extensions)):
        started = time.perf_counter()
        rows = {(tuple(s[-1]), rank) for s, rank in generate(parent, Fraction(1, 5), 13)}
        results[f"seidel_{name}_seconds"] = time.perf_counter()-started
        if expected is not None:
            assert rows == expected
        expected = rows
    results["seidel_extension_count"] = len(expected)
    rng, n = random.Random(721), args.clique_size
    adjacency = [0]*n
    for i in range(n):
        for j in range(i):
            if rng.random() < args.density:
                adjacency[i] |= 1 << j
                adjacency[j] |= 1 << i
    graph = args.out / "graph.bin"
    results["clique_parameters"] = {"vertices": n, "density": args.density, "seed": 721}
    write_graph(graph, adjacency)
    engine = CliqueSolver(adjacency, seconds=20)
    started = time.perf_counter()
    try:
        engine.maximum()
        complete = True
    except Stopped:
        complete = False
    results["clique_python"] = {"seconds": time.perf_counter()-started,
                               "best_size": len(engine.best), "complete": complete}
    binary = Path(__file__).parent / "native/build/clique_solver"
    started = time.perf_counter()
    subprocess.run([str(binary), "--graph", str(graph), "--out", str(args.out / "native"),
                    "--mode", "maximum", "--seconds", "20"], check=True)
    native = read_json(args.out / "native/status.json")
    results["clique_native"] = {"seconds": time.perf_counter()-started,
                               "best_size": native["best_size"], "complete": native["complete"]}
    if complete and native["complete"]:
        assert native["best_size"] == len(engine.best)
    save_json(args.out / "benchmark.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
