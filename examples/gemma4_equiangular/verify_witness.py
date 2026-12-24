"""Verify explicit or factored real equiangular-line witnesses without a model."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import isqrt
from pathlib import Path
import sys

import numpy as np


def explicit(z):
    from extremal.exact import matrix_rank, psd_rank

    x, g, equations = (z[k] for k in ('points', 'metric', 'equations'))
    d, q = int(z['dimension']), int(z['cosine_denominator'])
    n, width = x.shape
    assert n and 0 < d <= width and q > 1 and g.shape == (width, width) and np.array_equal(g, g.T)
    assert equations.shape == (width - d, width)
    assert matrix_rank(equations.tolist()) == width - d
    if (width > 1100 or any(a.min() < -1000 or a.max() > 1000 for a in (x, g))
            or (equations.size and (equations.min() < -1000 or equations.max() > 1000))):
        from extremal import get_problem

        problem = get_problem('equiangular_lines', dimension=d, alpha=f'1/{q}', metric=g.tolist())
        wide = x.astype(object)
        norms = ((wide @ g) * wide).sum(axis=1)
        assert norms[0] > 0 and (n == 1 or norms[0] % q == 0) and (norms == norms[0]).all()
        assert not (wide @ equations.T).any() and problem.verify(x.tolist())
        return n
    assert not (x.astype('i8') @ equations.T).any()
    # Isolated coordinates are positive diagonal entries. Check the coupled block exactly.
    active = np.flatnonzero(np.any(g != np.diag(g.diagonal()), axis=1))
    assert (g.diagonal() > 0).all()
    assert psd_rank(g[np.ix_(active, active)].tolist()) == len(active)
    # Bounds above keep every integer partial sum below 2**53, even in the second multiply.
    x = x.astype('f8')
    dual = x @ g.astype('f8')
    norm = int(dual[0] @ x[0])
    assert norm > 0 and (n == 1 or norm % q == 0)
    for i in range(0, n, 512):
        block = dual[i:i + 512] @ x[i:].T
        assert (block.diagonal() == norm).all()
        np.fill_diagonal(block, norm // q)
        assert (abs(block) == norm // q).all()
    return n


def walsh(a):
    a = a.astype('i4', order='C', copy=True)
    step = 1
    while step < a.shape[1]:
        pairs = a.reshape(-1, 2, step)
        first = pairs[:, 0].copy()
        pairs[:, 0] += pairs[:, 1]
        pairs[:, 1] = first - pairs[:, 1]
        step *= 2
    return a


def check_bases(bits):
    """Check each binary quadratic phase and nondegeneracy of every polar difference."""
    j, m = bits.shape
    k = m.bit_length() - 1
    sites = np.arange(m)
    polar = np.zeros((j, k), dtype='u2')
    expected = np.zeros_like(bits)
    for i in range(k):
        mask = 1 << i
        # Derivative of the phase in direction e_i with its constant removed.
        derivative = bits[:, mask ^ sites] ^ bits ^ bits[:, mask, None]
        for t in range(k):
            polar[:, i] |= derivative[:, 1 << t].astype('u2') << t
        # Each monomial appears once, at its highest set bit.
        lower = sites & (mask - 1)
        expected ^= (derivative[:, lower] ^ bits[:, mask, None]) * ((sites >> i) & 1).astype('u1')
    assert np.array_equal(bits, expected)
    a, b = np.tril_indices(j, -1)
    diff = polar[a] ^ polar[b]
    batch = np.arange(len(a))
    for i in range(k):
        pivot = i + np.argmax(diff[:, i:] & (1 << i), axis=1)
        row = diff[batch, pivot]
        assert (row & (1 << i)).all()
        diff[batch, pivot] = diff[:, i]
        rest = diff[:, i + 1:]
        rest ^= np.where(rest & (1 << i), row[:, None], np.uint16(0))


def check_bodies(bodies, phases, s):
    groups = defaultdict(list)
    for i, row in enumerate(bodies):
        groups[tuple(np.flatnonzero(row).tolist())].append(i)
    blocks = []
    singletons = set()
    for support, ids in groups.items():
        n = len(support)
        assert n == len(ids) and n and 0 not in support and isqrt(n)**2 == n
        if n == 1:
            assert abs(int(bodies[ids[0], support[0]])) == s
            singletons.add(support[0])
            continue
        # Order each affine support by a binary basis, then check its full character orbit.
        pivot = support[0]
        order = [0]
        for v in sorted(i ^ pivot for i in support):
            if v not in order:
                order += [i ^ v for i in order]
                assert len(order) <= n
        cols = [i ^ pivot for i in order]
        assert set(cols) == set(support) and s % isqrt(n) == 0
        block = bodies[np.ix_(ids, cols)].astype('i4')
        scale = s // isqrt(n)
        assert (abs(block) == scale).all()
        signs = block // scale
        spectrum = abs(walsh(signs * signs[0]))
        assert (spectrum.max(1) == n).all() and len(set(spectrum.argmax(1))) == n
        assert (abs(walsh(phases[:, cols] * signs[0])) == isqrt(n)).all()
        blocks.append((cols, block))
    for cols, _ in blocks:
        assert singletons.isdisjoint(cols)
    for (a, x), (b, y) in combinations(blocks, 2):
        common, ia, ib = np.intersect1d(a, b, return_indices=True)
        if len(common):
            dots = x[:, ia] @ y[:, ib].T
            assert ((dots == 0) | (dots == -2 * s)).all()


def factored(z):
    bits = np.unpackbits(z['phase_bits'], axis=1, bitorder='little')
    bodies, pure = z['body'], z['pure_signs']
    j, m = bits.shape
    s = isqrt(m)
    assert j > 0 and m in (1024, 4096) and j + m == int(z['dimension'])
    assert int(z['cosine_denominator']) == s + 1 and not bits[:, 0].any()
    assert bodies.ndim == 2 and bodies.shape[1] == m and bodies.dtype == np.int8
    assert pure.shape == (len(pure), j) and ((pure == -1) | (pure == 1)).all()
    check_bases(bits)
    check_bodies(bodies, 1 - 2 * bits.astype('i2'), s)
    previous = []
    for row in pure.tolist():
        v = Fraction(sum(row), j + s)
        tags = [a - v for a in row]
        assert (s * v)**2 + s * (1 + sum(t*t for t in tags)) == m + s
        for w, other in previous:
            assert abs(s*s*v*w + s * (1 + sum(a*b for a, b in zip(tags, other)))) == s
        previous.append((v, tags))
    return j * m + len(bodies) + len(pure)


def verify(path):
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    with np.load(path, allow_pickle=False) as z:
        expected = {'points', 'metric', 'equations'} if 'points' in z else {'phase_bits', 'body', 'pure_signs'}
        assert len(z.files) == 5 and set(z.files) == expected | {'dimension', 'cosine_denominator'}
        assert z['dimension'].ndim == z['cosine_denominator'].ndim == 0
        assert all(z[k].dtype.kind == 'i' or (k == 'phase_bits' and z[k].dtype == np.uint8) for k in z.files)
        count = explicit(z) if 'points' in z else factored(z)
        return int(z['dimension']), count, int(z['cosine_denominator'])


if __name__ == '__main__':
    if len(sys.argv) == 1:
        raise SystemExit('Pass one or more witness NPZ paths')
    for arg in sys.argv[1:]:
        d, count, q = verify(Path(arg))
        print(f'{arg}  dimension {d}  lines {count}  absolute cosine 1/{q}', flush=True)
