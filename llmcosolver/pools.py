"""Reproducible geometric benchmark pools, separate from generic search/training."""

import random
from extremal import Pool, get_problem
from extremal.constructions import equiangular, kissing
from extremal.exact import direction, dot, metric_apply


def geometric_pool(problem, dimension, *, seed=17, rotations=2):
    rng = random.Random(seed)
    d = dimension
    if problem == "kissing_number":
        if d not in range(3, 9):
            raise ValueError("collector kissing dimensions are3..8")
        p, vectors = kissing(d)
        family = "kissing/D_roots" if d <= 5 else "kissing/E_roots"
        split = "train" if d <= 5 else "validation"
    elif problem == "equiangular_lines":
        if d not in (2, 4, 5, 6, 7, 23):
            raise ValueError("supported line collection dimensions:2,4,5,6,7,23")
        if d in (4, 5):
            _, vectors = equiangular(6, coordinates=True)
            p = get_problem(problem, dimension=d, alpha="1/3")
        else:
            p, vectors = equiangular(d, coordinates=True)
        family = (
            "equiangular/simplex"
            if d == 2
            else "equiangular/witt"
            if d == 23
            else "equiangular/alpha_1_3"
        )
        split = "test" if d == 2 else "validation" if d == 23 else "train"
    else:
        raise ValueError("unknown geometric family")
    indices = list(range(len(vectors)))
    if problem == "equiangular_lines" and d == 4:
        indices = [i for i, v in enumerate(vectors) if sum(v[:4]) == 0 and v[4] == v[5]]
    elif problem == "equiangular_lines" and d == 5:
        indices = [i for i, v in enumerate(vectors) if sum(v[:5]) == v[5]]
    width = len(vectors[0])
    metric = p.metric_for(width)
    parents = [vectors]
    for _ in range(rotations):
        positions = rng.sample(range(width), min(3, width))
        values = [rng.randint(1, 5) for _ in positions]
        if width > d:
            values[-1] = -sum(values[:-1])
        u = [0] * width
        for i, v in zip(positions, values):
            u[i] = v
        mu = metric_apply(metric, u)
        norm = dot(u, mu)
        parents.append(
            [[norm * x - 2 * dot(v, mu) * y for x, y in zip(v, u)] for v in vectors]
        )
    items = []
    mapping = {}
    targets = []
    for parent in parents:
        assert p.verify([parent[i] for i in indices])
        ids = []
        for row in parent:
            row = direction(row, unoriented=p.unoriented)
            if row not in mapping:
                mapping[row] = len(items)
                items.append(row)
            ids.append(mapping[row])
        targets.append(tuple(sorted(ids[i] for i in indices)))
    if problem == "kissing_number":
        for j in range(width):
            for sign in (-1, 1):
                row = tuple(sign * int(i == j) for i in range(width))
                if row not in mapping:
                    mapping[row] = len(items)
                    items.append(row)
    return Pool(p, items, target=targets[0], family=family), targets, split


def greedy_selection(pool, rng, initial=()):
    selected = list(initial)
    order = list(range(len(pool.items)))
    rng.shuffle(order)
    for item in order:
        if pool.can_add(selected, item):
            selected.append(item)
    return tuple(sorted(selected))
