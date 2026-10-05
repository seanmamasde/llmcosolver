"""Primary witnesses -> balanced instances -> exact construction teachers."""

import json
import random
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from extremal import ConstructionEnv, GramEnv, get_problem, load_witnesses
from extremal.domain import salem_domain
from extremal.exact import Quadratic, angle, dot, rational


def angle_key(spec):
    value = angle(spec)
    square = value * value
    return square.a if isinstance(square, Quadratic) and not square.b else square


def witness_matrix(record):
    """Return the exact matrix already supplied by a primary witness."""
    solution = record["solution"]
    if isinstance(solution, dict) and "seidel" in solution:
        return tuple(tuple(row) for row in solution["seidel"])
    if isinstance(solution, dict) and "gram" in solution:
        return tuple(tuple(rational(x) for x in row) for row in solution["gram"])
    # Optional old coordinate tables can be normalized when all products are rational.
    problem = get_problem(record["problem"], **record["parameters"])
    rows = problem.directions(solution)
    transformed, norms = problem.products(rows)
    gram = []
    for i in range(len(rows)):
        result = []
        for j in range(len(rows)):
            product = norms[i] * norms[j]
            denominator = isqrt(product)
            if denominator * denominator != product:
                raise ValueError(
                    "use an exact Gram/Seidel witness for irrational normalized coordinates"
                )
            result.append(Fraction(dot(rows[i], transformed[j]), denominator))
        gram.append(tuple(result))
    return tuple(gram)


@dataclass(frozen=True)
class EpisodeConfig:
    horizon: int = 192
    max_points: int = 256
    empty_probability: float = 0.25
    angle_grid: tuple = ()
    permute: bool = True

    def __post_init__(self):
        if (
            self.horizon < 1
            or self.max_points < 1
            or not 0 <= self.empty_probability <= 1
        ):
            raise ValueError("invalid episode configuration")
        for value in self.angle_grid:
            angle(value)


@dataclass
class Episode:
    env: object
    actions: list
    target: object
    parameters: dict

    def teacher_states(self):
        env = self.env.clone()
        for action in self.actions:
            before = env.clone()
            _, _, _, _, info = env.step(action)
            if info["invalid_action"]:
                raise ValueError("teacher action failed exact environment replay")
            yield before, json.dumps(before.action_dict(action), separators=(",", ":"))


def build_episode(record, config=EpisodeConfig(), *, seed=17):
    name, parameters = record["problem"], record["parameters"]
    problem = get_problem(name, **parameters)
    solution = record["solution"]
    if not problem.verify(solution):
        raise ValueError("infeasible primary witness")
    size = int(problem.objective(solution))
    if not size:
        raise ValueError("construction teachers need a nonempty witness")
    rng = random.Random(seed)
    order = list(range(size))
    if config.permute:
        rng.shuffle(order)
    prefix = (
        0
        if rng.random() < config.empty_probability or size == 1
        else rng.randrange(1, size)
    )
    if config.horizon < size - prefix + 1:
        raise ValueError("horizon cannot contain teacher construction plus STOP")
    if name == "salem_spencer":
        values = [solution[i] for i in order]
        env = ConstructionEnv(
            salem_domain(parameters["n"]), horizon=config.horizon, allow_early_stop=True
        )
        env.reset(seed=seed, options={"selected": [x - 1 for x in values[:prefix]]})
        actions = [x - 1 for x in values[prefix:]] + [2 * env.size]
        return Episode(env, actions, sorted(values), parameters)
    if size > config.max_points:
        raise ValueError("max_points is smaller than the witness")
    matrix = witness_matrix(record)
    matrix = tuple(tuple(matrix[i][j] for j in order) for i in order)
    if name == "equiangular_lines":
        if not config.angle_grid:
            raise ValueError("an explicit angle_grid is required")
        supplied = (
            solution.get("alpha", parameters.get("alpha"))
            if isinstance(solution, dict)
            else parameters.get("alpha")
        )
        if supplied is None:
            raise ValueError("equiangular teachers require an explicit witness angle")
        matches = [a for a in config.angle_grid if angle_key(a) == angle_key(supplied)]
        if not matches:
            raise ValueError("witness angle is outside the configured search grid")
        spec = matches[0]
        problem = get_problem(name, dimension=parameters["dimension"], alpha=spec)
        if "seidel" not in solution:
            a = angle(spec)
            matrix = tuple(
                tuple(
                    0 if i == j else 1 if not (x - a) else -1 if not (x + a) else 0
                    for j, x in enumerate(row)
                )
                for i, row in enumerate(matrix)
            )
        target = {"seidel": [list(r) for r in matrix], "alpha": spec}
    else:
        target = {"gram": [[str(x) for x in row] for row in matrix]}
    env = GramEnv(problem, horizon=config.horizon, max_points=config.max_points)
    initial = env.solution(tuple(tuple(row[:prefix]) for row in matrix[:prefix]))
    env.reset(seed=seed, options={"solution": initial})
    actions = [
        env.parse_action(
            {
                "action": "ADD",
                "row": list(matrix[i][:i])
                if env.lines
                else [str(x) for x in matrix[i][:i]],
            }
        )
        for i in range(prefix, size)
    ]
    actions.append(env.parse_action({"action": "STOP"}))
    if any(a is None for a in actions):
        raise ValueError("teacher is not representable by the configured grammar")
    return Episode(env, actions, target, parameters)


class WitnessSampler:
    """Uniform size/dimension first, then a witness; no row-count dominance."""

    def __init__(self, problem, data, size_range, *, angle_grid=(), statuses=None):
        if len(size_range) != 2 or not 1 <= size_range[0] <= size_range[1]:
            raise ValueError("explicit inclusive training size range required")
        self.problem, self.groups = problem, {}
        key = "n" if problem == "salem_spencer" else "dimension"
        filters = {"n_range" if key == "n" else "dimension_range": size_range}
        for row in load_witnesses(
            problem, data, statuses=statuses, verify=True, **filters
        ):
            if problem == "equiangular_lines":
                value = row["solution"]
                spec = (
                    value.get("alpha", row["parameters"].get("alpha"))
                    if isinstance(value, dict)
                    else row["parameters"].get("alpha")
                )
                if spec is None or not any(
                    angle_key(spec) == angle_key(a) for a in angle_grid
                ):
                    continue
            self.groups.setdefault(row["parameters"][key], []).append(row)
        if not self.groups:
            raise ValueError("no training witnesses match sizes and configured angles")
        self.sizes = sorted(self.groups)

    def sample(self, seed):
        rng = random.Random(seed)
        return rng.choice(self.groups[rng.choice(self.sizes)])

    def summary(self):
        return {
            "problem": self.problem,
            "sampling": "uniform_size_then_witness",
            "witnesses_per_size": {str(k): len(self.groups[k]) for k in self.sizes},
        }
