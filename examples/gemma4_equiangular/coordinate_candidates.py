"""Finite coordinate banks derived from a starting system, with stable candidate IDs."""
from itertools import combinations, product
import random

import numpy as np


def plane_extensions(x, seed):
    """Enumerate direct extensions of the rank-68, 43-block plane parent."""
    if x.shape != (344, 69) or not np.isin(x, [-2, 0, 2]).all():
        raise ValueError('expected the 344-line plane parent')
    x = x // 2
    pairs, single = [], []
    for block in x.reshape(43, 8, 69):
        ids = np.flatnonzero(block[0])
        a = block[:, ids]
        if a.shape != (8, 9) or not (abs(a) == 1).all():
            raise ValueError('invalid plane support')
        ((i, j),) = np.argwhere(np.triu(abs(a.T @ a) == 8, 1))
        p, q = int(ids[i]), int(ids[j])
        pairs.append((p, q, -int(a[0, i]*a[0, j])))
        single.append(set(map(int, ids)) - {p, q})
    marked = sorted(set(range(69)) - set.union(*single))
    fixed = [i for i, (p, q, _) in enumerate(pairs) if p in marked and q in marked]
    orient = {marked[0]: 1}
    while len(orient) < len(marked):
        old = len(orient)
        for i in fixed:
            p, q, sign = pairs[i]
            if p in orient:
                orient[q] = orient[p]*sign
            if q in orient:
                orient[p] = orient[q]*sign
        if old == len(orient):
            raise ValueError('disconnected repeated columns')
    normal = np.array([orient.get(i, 0) for i in range(69)])
    if (x @ normal).any():
        raise ValueError('inconsistent column signs')
    covers = {p: sum(1 << i for i in fixed if p in single[i]) for p in range(69)}

    def cover(left, cost, used):
        if not left:
            if cost == 0:
                yield used
        elif cost > 0:
            first = (left & -left).bit_length()-1
            for p in sorted(single[first]):
                if not covers[p] & ~left:
                    yield from cover(left ^ covers[p], cost-1, used+[p])

    # One active Hadamard column per block. Balanced cuts use half coordinates.
    rows = set()
    cuts = [()]
    if len(marked) % 4 == 0:
        cuts.extend((marked[0], *part) for part in combinations(marked[1:], len(marked)//2-1))
    for cut in cuts:
        v = normal.copy() if cut else np.zeros_like(normal)
        if cut:
            v[list(cut)] *= -1
        left = sum(1 << i for i in fixed if (pairs[i][0] in cut) == (pairs[i][1] in cut))
        for ids in cover(left, (36-int(v@v))//4, []):
            signs = np.array(list(product((-2, 2), repeat=len(ids))), dtype=np.int64)
            if not cut:
                signs = signs[::2]
            y = np.tile(v, (len(signs), 1))
            y[:, ids] = signs
            for a in y[(abs(y@x.T) == 2).all(1)]:
                rows.add(tuple((a*np.sign(a[np.flatnonzero(a)[0]])).tolist()))
    for row in sorted(rows):
        yield 'cover', row
    rng = random.Random(seed)
    for block in x.reshape(43, 8, 69):
        for row in block[:2]:
            y = row.copy()
            y[rng.choice(np.flatnonzero((normal == 0) & (row != 0)))] *= -1
            yield 'sign', y.tolist()


def kernel_flip(coefficients, rng):
    """Sample a binary sign-change mask preserving the chosen product residues."""
    a = coefficients % 2
    pivot = []
    for j in range(a.shape[1]):
        k = len(pivot)
        nz = np.flatnonzero(a[k:, j])
        if not len(nz):
            continue
        a[[k, k+nz[0]]] = a[[k+nz[0], k]]
        clear = a[:, j].astype(bool)
        clear[k] = False
        a[clear] ^= a[k]
        pivot.append(j)
    mask = rng.integers(2, size=a.shape[1])
    mask[pivot] = 0
    mask[pivot] = (a[:len(pivot)] @ mask) % 2
    return mask


def candidates(x, metric, d, seed):
    """Sample sign changes, signed quartets, parity moves and lifts from this input."""
    rng = np.random.default_rng(seed)
    dual = x @ metric
    norm = int(dual[0] @ x[0])
    if d >= 67:
        # Treat each centered seven as one sign variable to preserve the equations.
        groups = np.r_[np.repeat(np.arange(3), 7), np.arange(3, 53)]
    else:
        groups = np.arange(d)
    for _ in range(128):
        ids = rng.choice(len(x), 4, replace=False)
        a, b = x[ids[:2]]
        nz = np.unique(groups[a != 0])
        y = a.copy()
        y[groups == rng.choice(nz)] *= -1
        yield 'sign', y.tolist()
        z = rng.choice([-1, 1], 4) @ x[ids]
        if z @ metric @ z == 4*norm:
            yield 'quartet', z.tolist()
        # Flipping a subset subtracts twice its contribution to each pivot dot.
        pivots = dual[rng.choice(len(x), max(1, len(nz)//2), replace=False)]
        coeff = np.stack([(pivots[:, groups == j] @ a[groups == j]) for j in nz], axis=1)
        # Remove the common factor so even input scales do not zero the parity test.
        coeff //= np.maximum(1, np.gcd.reduce(abs(coeff), axis=1, keepdims=True))
        flip = kernel_flip(coeff, rng)
        y = a.copy()
        y[np.isin(groups, nz[flip == 1])] *= -1
        yield 'kernel', y.tolist()
        if d < 67:
            # At norm 392 a positively oriented pair leaves 672 units in metric 2I.
            y = a + (1 if a @ metric @ b > 0 else -1)*b
            tail = rng.choice(np.arange(43, d), 3, replace=False)
            y[tail] = rng.choice([-1, 1], 3)*[16, 8, 4]
            if y @ metric @ y != 4*norm:
                raise ValueError('unexpected Taylor lift norm')
            yield 'lift', y.tolist()
        else:
            # The missing norm is 784. Axial weight 70 also permits 25^2+8^2+5^2+70.
            y = a + (1 if a @ metric @ b > 0 else -1)*b
            free = np.flatnonzero(y[21:70] == 0) + 21
            if d == 68 and not y[-1] and rng.integers(2):
                y[-1] = rng.choice([-1, 1])
                tail = [25, 8, 5]
            else:
                tail = [14]*4
            if len(free) >= len(tail):
                y[rng.choice(free, len(tail), replace=False)] = rng.choice([-1, 1], len(tail))*tail
                if y @ metric @ y != 4*norm:
                    raise ValueError('unexpected plane lift norm')
                yield 'lift', y.tolist()
