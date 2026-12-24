"""Reproducible geometric benchmark pools, separate from generic search/training."""

import random
from math import isqrt

from extremal import Pool, get_problem
from extremal.constructions import equiangular, kissing
from extremal.exact import Quadratic, direction, dot, metric_apply, rational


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


def circle_candidates(u, v, axis, slopes):
    """Rotate an equal-norm chord through a free Euclidean axis at exact rational slopes."""
    if (len(u) != len(v) or type(axis) is not int or not 0 <= axis < len(u)
            or any(type(t) is not int for row in (u, v) for t in row)
            or u[axis] or v[axis] or dot(u, u) != dot(v, v)):
        raise ValueError('expected equal-length integer endpoints with a shared zero axis')
    delta = [b - a for a, b in zip(u, v, strict=True)]
    length = dot(delta, delta)
    if not length:
        raise ValueError('the endpoints must differ')
    for slope in slopes:
        t = rational(slope)
        p, q = t.numerator, t.denominator
        # Clear the denominator of the rational parametrization before reducing the ray.
        weight = length * q*q
        scale = weight + 4*p*p
        row = [scale*a + weight*b for a, b in zip(u, delta, strict=True)]
        row[axis] = 2*length*p*q
        yield direction(row)


def _quadratic_jitter(problem, x, rng, scale):
    # Rotate pairs of physical axes by 90 degrees in both coefficient blocks.
    d = problem.dimension
    axes = list(range(d))
    rng.shuffle(axes)
    if d % 2:
        coords = [Quadratic(x[i], x[d+i], problem.radicand) for i in axes]
        if (2 * sum(v*v for v in coords) - 3 * coords[-1] * coords[-1]).sign() < 0:
            axes[0], axes[-1] = axes[-1], axes[0]
    tangent = [0] * len(x)
    for j, k in zip(axes[::2], axes[1::2]):
        for off in (0, d):
            tangent[off+j], tangent[off+k] = -x[off+k], x[off+j]
    # The tangent's squared length lies between one third and all of the ray's.
    for factor, sign in ((scale, 1), (1, -1), (1, 1)):
        yield problem.direction([factor*a + sign*b for a, b in zip(x, tangent)])


def jitter_kissing(spec, *, seed, scale):
    """Perturb original rays and propose compatible split pairs, retaining every old ID."""
    if spec.get('problem') != 'kissing_number' or type(scale) is not int or scale < 2:
        raise ValueError('jitter requires a kissing-number pool and an integer scale >= 2')
    if 'selected' not in spec or 'frontier' in spec:
        raise ValueError('jitter needs selected IDs and generates its own frontier')
    pool = Pool.from_spec(spec)
    selected = spec['selected']
    if not selected or not pool.feasible(selected):
        raise ValueError('jitter requires a nonempty feasible starting selection')
    rng = random.Random(seed)
    items = list(pool.items)
    seen = set(items)
    sources, small_steps = [], []
    metric = None if pool.problem.radicand else pool.problem.metric_for(len(items[0]))
    for i in selected:
        x = pool.items[i]
        if pool.problem.radicand:
            for k, y in enumerate(_quadratic_jitter(pool.problem, x, rng, scale)):
                if y in seen:
                    continue
                if k == 0:
                    small_steps.append(len(items))
                items.append(y)
                seen.add(y)
                sources.append(i)
            continue
        steps = [(j, sign) for j in range(len(x)) for sign in (-1, 1)]
        rng.shuffle(steps)
        for j, sign in steps:
            y = [a * scale for a in x]
            y[j] += sign * max(map(abs, x))
            y = direction(y)
            if y not in seen:
                small_steps.append(len(items))
                items.append(y)
                seen.add(y)
                sources.append(i)
                break
        # Small perturbations alone can only replace their own originals one for one.
        mx = metric_apply(metric, x)
        q = dot(x, mx)
        for j, _ in steps:
            r = q * metric[j][j] - mx[j] ** 2
            if not r:
                continue
            # t is perpendicular to x and ||t||^2 = q*r. Taking a^2 <= 3*r gives a 60+ degree split.
            t = [q * int(j == k) - mx[j] * u for k, u in enumerate(x)]
            a = isqrt(3 * r)
            for sign in (-1, 1):
                y = direction([a * u + sign * v for u, v in zip(x, t, strict=True)])
                if y not in seen:
                    items.append(y)
                    seen.add(y)
                    sources.append(i)
            break
    if not sources:
        raise ValueError('no distinct jittered directions at this scale')
    return dict(spec, items=[list(x) for x in items], frontier=list(range(len(pool.items), len(items))),
                jitter=dict(seed=seed, scale=scale, sources=sources, small_steps=small_steps))


def greedy_selection(pool, rng, initial=()):
    selected = list(initial)
    order = list(range(len(pool.items)))
    rng.shuffle(order)
    for item in order:
        if pool.can_add(selected, item):
            selected.append(item)
    return tuple(sorted(selected))
