"""Primary witness enumeration with explicit global and restricted-instance claims."""

import argparse
import gzip
import json
import subprocess
import time
from fractions import Fraction
from itertools import combinations, product
from math import comb, isfinite
from pathlib import Path

from extremal import get_problem
from extremal.constructions import kissing
from extremal.exact import matrix_rank, psd_rank

from clique import CliqueSolver, Stopped
from geometry import (
    gram_key,
    labelled_seidel_count,
    parse_alpha,
    seidel_extensions,
    seidel_key,
    basis_inverse,
    seidel_gram,
)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if path.suffix == ".gz":
        with gzip.open(temporary, "wt") as handle:
            json.dump(value, handle)
    else:
        temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def read_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    return json.loads(path.read_text())


def global_status(size, reference):
    if reference.upper is not None and size > reference.upper:
        raise ValueError("witness exceeds a rigorous global upper bound")
    if reference.upper is not None and size == reference.upper:
        return "globally_optimal"
    if size == reference.lower and reference.status == "published_bounds":
        return "matches_published_lower_bound"
    if (
        reference.lower is not None
        and size > reference.lower
        and reference.status == "published_bounds"
    ):
        return "improves_published_lower_bound"
    return "verified_lower_bound"


def write_witnesses(out, header, witnesses, summary):
    path = out / "witnesses.jsonl.gz"
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as handle:
        for row in (
            {"record": "instance", "schema": "extremal.witness.v1", **header},
            *witnesses,
            {"record": "summary", **summary},
        ):
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)
    save_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def equiangular(args):
    started = time.monotonic()
    spec, alpha = parse_alpha(args.alpha)
    problem = get_problem("equiangular_lines", dimension=args.dimension, alpha=spec)
    params = {"dimension": args.dimension, "alpha": spec}
    deadline = time.monotonic() + args.seconds if args.seconds else float("inf")
    state_path = args.out / "state.json.gz"
    if args.resume and state_path.exists():
        state = read_json(state_path)
        if state["parameters"] != params:
            raise ValueError("resume parameters differ")
    else:
        if state_path.exists():
            raise ValueError("use --resume for an existing census")
        state = {
            "parameters": params,
            "order": 1,
            "parents": [[[0]]],
            "cursor": 0,
            "children": [],
            "extensions": 0,
            "complete": False,
        }
    upper = problem.reference.upper
    ceiling = min(args.max_order, upper) if upper is not None else args.max_order
    reason = "order_limit"
    while not state["complete"] and state["order"] < ceiling:
        children = {seidel_key(s): s for s in state["children"]}
        try:
            for cursor in range(state["cursor"], len(state["parents"])):
                if time.monotonic() >= deadline:
                    raise Stopped("time_limit")
                if len(children) >= args.max_states:
                    raise Stopped("state_limit")
                parent = state["parents"][cursor]
                for child, rank in seidel_extensions(parent, alpha, args.dimension):
                    key = seidel_key(child)
                    children.setdefault(key, child)
                    state["extensions"] += 1
                # An entire parent is the restart unit: no legal row is lost.
                state["cursor"] = cursor + 1
            if not children:
                state["complete"] = True
                reason = "no_extension"
                break
            state["order"] += 1
            state["parents"] = list(children.values())
            state["children"] = []
            state["cursor"] = 0
            save_json(
                args.out / "levels" / f"order_{state['order']:03d}.json.gz",
                state["parents"],
            )
            save_json(state_path, state)
            print(
                f"COMPLETE_LEVEL order={state['order']} classes={len(state['parents'])}",
                flush=True,
            )
        except Stopped as stop:
            state["children"] = list(children.values())
            reason = str(stop)
            break
    if state["order"] == upper:
        state["complete"] = True
        reason = "rigorous_upper_bound"
    if state["complete"] and reason == "order_limit":
        reason = "previously_completed"
    save_json(state_path, state)
    representatives = state["children"] or state["parents"]
    total_classes = len(representatives)
    output_capped = total_classes > args.max_witnesses
    representatives = representatives[: args.max_witnesses]
    size = len(representatives[0])
    witnesses = []
    presentations = 0
    for index, seidel in enumerate(representatives):
        solution = {"seidel": seidel, "alpha": spec}
        if not problem.verify(solution):
            raise AssertionError("census produced an invalid Seidel witness")
        rank = len(basis_inverse(seidel_gram(seidel, alpha))[0])
        count = labelled_seidel_count(seidel)
        presentations += count
        witnesses.append(
            {
                "record": "witness",
                "class_index": index,
                "objective": size,
                "rank": rank,
                "global_status": global_status(size, problem.global_reference),
                "labelled_presentations": count,
                "solution": solution,
            }
        )
    optimum_proven = state["complete"] or size == upper
    summary = {
        "problem": "equiangular_lines",
        "parameters": {"dimension": args.dimension},
        "search_parameters": {"alpha": spec},
        "search_scope": "fixed_angle",
        "global_enumeration_complete": None,
        "best_size": size,
        "instance_optimal_size": size if optimum_proven else None,
        "optimality_proven": optimum_proven,
        "enumeration_complete": state["complete"] and not output_capped,
        "search_enumeration_complete": state["complete"],
        "output_capped": output_capped,
        "complete_through_order": state["order"],
        "global_status": global_status(size, problem.global_reference),
        "global_reference": problem.global_reference.as_dict(),
        "witness_count": len(witnesses),
        "geometric_class_count": total_classes,
        "covered_labelled_presentations": presentations,
        "extensions": state["extensions"],
        "stop_reason": "witness_limit" if output_capped else reason,
        "seconds": time.monotonic() - started,
    }
    write_witnesses(
        args.out,
        {
            "problem": "equiangular_lines",
            "parameters": {"dimension": args.dimension},
            "search_parameters": {"alpha": spec},
            "search_scope": "all_Seidel_systems_at_fixed_dimension_and_angle",
            "equivalence": "signed_permutation",
        },
        witnesses,
        summary,
    )


def kissing_pool(dimension, family):
    if family == "construction":
        problem, vectors = kissing(dimension)
        return problem, vectors, list(range(len(vectors)))
    if dimension < 4:
        raise ValueError(
            "norm4 pool requires dimension >= 4; use construction for dimensions 1..3"
        )
    problem = get_problem("kissing_number", dimension=dimension)
    vectors = [
        [2 * sign * int(i == j) for i in range(dimension)]
        for j in range(dimension)
        for sign in (-1, 1)
    ]
    warm = list(range(2 * dimension))
    for support in combinations(range(dimension), 4):
        affine_plane = dimension == 8 and any(
            {x for x in range(8) if (x & a).bit_count() % 2 == b} == set(support)
            for a in range(1, 8)
            for b in (0, 1)
        )
        for signs in product((-1, 1), repeat=4):
            vector = [0] * dimension
            for i, sign in zip(support, signs):
                vector[i] = sign
            if dimension == 4 or affine_plane:
                warm.append(len(vectors))
            vectors.append(vector)
    return problem, vectors, warm


def kissing_census(args):
    started = time.monotonic()
    if (
        args.pool == "norm4"
        and 2 * args.dimension + 16 * comb(args.dimension, 4) > args.max_candidates
    ):
        raise ValueError("candidate count exceeds --max-candidates")
    problem, vectors, warm = kissing_pool(args.dimension, args.pool)
    if len(vectors) > args.max_candidates:
        raise ValueError("candidate count exceeds --max-candidates")
    # These generated pools have one common exact squared norm.
    problem.directions(vectors)  # Reject duplicate rays and malformed coordinates.
    rows = [tuple(vector) for vector in vectors]  # Retain their common norm.
    transformed, norms = problem.products(rows)
    if len(set(norms)) != 1:
        raise ValueError("this collector requires a common-norm pool")
    from extremal.exact import dot

    norm = norms[0]
    products = [[dot(a, b) for b in transformed] for a in rows]
    adjacency = [
        sum(1 << j for j in range(len(rows)) if j != i and 2 * products[i][j] <= norm)
        for i in range(len(rows))
    ]
    engine = CliqueSolver(adjacency, seconds=args.seconds, max_nodes=args.max_nodes)
    if not problem.verify([vectors[i] for i in warm]):
        raise AssertionError("invalid construction warm start")
    optimum_proven = len(warm) == problem.reference.upper
    engine.best = warm
    complete, reason = False, "exhausted"
    classes, count = {}, 0
    params = {"dimension": args.dimension}
    path = args.out / "witnesses.jsonl.gz"
    temporary = path.with_suffix(".tmp")
    handle = gzip.open(temporary, "wt")

    def write(row):
        handle.write(json.dumps(row, allow_nan=False) + "\n")

    write(
        {
            "record": "instance",
            "schema": "extremal.witness.v1",
            "problem": "kissing_number",
            "parameters": params,
            "search_parameters": {"pool": args.pool},
            "search_scope": "finite_coordinate_pool",
            "equivalence": "point_permutation",
        }
    )

    def emit(ids):
        nonlocal count
        selected = [vectors[i] for i in ids]
        if not problem.verify(selected):
            raise AssertionError("clique produced an invalid kissing witness")
        gram = [[Fraction(products[i][j], norm) for j in ids] for i in ids]
        key = gram_key(gram)
        class_index = classes.setdefault(key, len(classes))
        write(
            {
                "record": "witness",
                "class_index": class_index,
                "candidate_ids": ids,
                "objective": len(ids),
                "rank": matrix_rank(selected),
                "global_status": global_status(len(ids), problem.reference),
                "solution": {"gram": [[str(x) for x in row] for row in gram]},
            }
        )
        count += 1

    try:
        if not optimum_proven:
            engine.maximum(warm)
            optimum_proven = True
        for solution in engine.enumerate(len(engine.best)):
            emit(solution)
            if count >= args.max_witnesses:
                raise Stopped("witness_limit")
        complete = True
    except Stopped as stop:
        reason = str(stop)
    if not count:
        emit(sorted(engine.best))
    size = len(engine.best)
    summary = {
        "problem": "kissing_number",
        "parameters": params,
        "search_parameters": {"pool": args.pool},
        "search_scope": "finite_coordinate_pool",
        "global_enumeration_complete": None,
        "best_size": size,
        "instance_optimal_size": size if optimum_proven else None,
        "optimality_proven": optimum_proven,
        "enumeration_complete": complete,
        "candidate_count": len(vectors),
        "global_status": global_status(size, problem.reference),
        "global_reference": problem.reference.as_dict(),
        "witness_count": count,
        "geometric_class_count": len(classes),
        "nodes": engine.nodes,
        "stop_reason": reason,
        "seconds": time.monotonic() - started,
    }
    save_json(
        args.out / "pool.json.gz",
        {"parameters": problem.parameters(), "vectors": vectors},
    )
    write({"record": "summary", **summary})
    handle.close()
    temporary.replace(path)
    save_json(args.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--problem",
        choices=("salem_spencer", "equiangular_lines", "kissing_number"),
        required=True,
    )
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--dimension", type=int)
    size.add_argument("--n", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--alpha", default="1/3")
    parser.add_argument("--pool", choices=("construction", "norm4"), default="norm4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--max-order", type=int, default=28)
    parser.add_argument("--max-states", type=int, default=100000)
    parser.add_argument("--max-nodes", type=int, default=0)
    parser.add_argument("--max-witnesses", type=int, default=100000)
    parser.add_argument("--max-candidates", type=int, default=2000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        (args.dimension if args.dimension is not None else args.n) < 1
        or not isfinite(args.seconds)
        or args.seconds < 0
        or args.max_nodes < 0
        or min(args.max_order, args.max_states, args.max_witnesses, args.max_candidates)
        < 1
    ):
        parser.error("invalid search limits")
    if args.out.exists() and not args.resume:
        parser.error("output exists; choose a new directory or --resume")
    if args.resume and args.problem != "equiangular_lines":
        parser.error(
            "--resume currently applies to the Seidel census; use a new output for other solvers"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    if args.problem == "salem_spencer":
        if args.n is None:
            parser.error("Salem-Spencer requires --n")
        binary = Path(__file__).parent / "salem_spencer/build/solver"
        command = [
            str(binary),
            "--n",
            str(args.n),
            "--threads",
            str(args.threads),
            "--seconds",
            str(args.seconds),
            "--limit",
            str(args.max_witnesses),
            "--verify",
            "--format",
            "jsonl",
        ]
        summary = None
        path = args.out / "witnesses.jsonl.gz"
        temporary = path.with_suffix(".tmp")
        with (
            (args.out / "solver.log").open("w") as log,
            gzip.open(temporary, "wt") as handle,
        ):
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=log, text=True
            )
            for line in process.stdout:
                row = json.loads(line)
                handle.write(line)
                if row["record"] == "summary":
                    summary = {
                        "problem": "salem_spencer",
                        "parameters": {"n": args.n},
                        "search_scope": "global",
                        **row,
                    }
            if process.wait() or summary is None:
                raise RuntimeError("native solver failed; see solver.log")
        temporary.replace(path)
        save_json(args.out / "summary.json", summary)
        print(json.dumps(summary), flush=True)
    elif args.dimension is None:
        parser.error("geometric problems require --dimension")
    elif args.problem == "equiangular_lines":
        equiangular(args)
    else:
        kissing_census(args)


if __name__ == "__main__":
    main()
