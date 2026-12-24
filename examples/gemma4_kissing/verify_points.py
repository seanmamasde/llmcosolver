"""Exact signed pair checks for integer or quadratic kissing witnesses."""
import sys
from math import isqrt
from pathlib import Path

import numpy as np
from extremal import get_problem
from extremal.certificates import integer_coordinates
from extremal.exact import psd_rank
from extremal.problems.kissing_number.blocks import (
    bounded_pairs,
    quadratic_blocks,
    wide_compatible,
)


def verify(path):
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    with np.load(path, allow_pickle=False) as z:
        assert len(z.files) == len(set(z.files)) and z['dimension'].ndim == 0
        d = int(z['dimension'])
        if set(z.files) == {'dimension', 'a', 'b', 'r'}:
            a, b, r = z['a'], z['b'], z['r']
            assert r.ndim == 0 and all(v.dtype.kind == 'i' for v in (z['dimension'], a, b, r))
            assert len(a) and a.shape == b.shape == (len(a), d)
            problem = get_problem('kissing_number', dimension=d, radicand=int(r))
            valid = quadratic_blocks(a, b, int(r))
            if valid is None:
                valid = problem.verify(np.hstack((a, b)).tolist())
            if not valid:
                raise ValueError('Invalid quadratic directions')
            return d, len(a), len(a) * (len(a) - 1) // 2
        if 'count' in z:
            raise ValueError('Use p48.py for shell files')
        d, x, g = integer_coordinates(z)
    if x.dtype.kind == 'O' and x.shape[1] == d and np.array_equal(g, np.eye(d, dtype=int)):
        if not wide_compatible(x.tolist()):
            raise ValueError('Invalid wide integer directions')
        return d, len(x), len(x) * (len(x) - 1) // 2
    if (x.dtype.kind == 'O' or d > 41 or x.shape[1] != d or x.min() < -1000 or x.max() > 1000
            or g.min() < -100 or g.max() > 100):
        problem = get_problem('kissing_number', dimension=d, metric=g.tolist())
        assert problem.verify(x.tolist())
        return d, len(x), len(x) * (len(x) - 1) // 2
    assert psd_rank(g.tolist()) == d
    dual = x.astype('i4') @ g.astype('i4')
    norms = (dual.astype('i8') * x).sum(axis=1)
    assert norms.min() > 0
    # Grouping by squared norm gives one exact threshold for an entire block.
    groups = []
    for norm in np.unique(norms):
        ids = norms == norm
        a, b = x[ids], dual[ids]
        groups.append((int(norm), a, b, int(abs(a).max()), int(abs(b).max())))
    checked = 0
    for i, (n, a, _, u, _) in enumerate(groups):
        for j, (m, _, b, _, v) in enumerate(groups[i:], i):
            # Products and every partial sum are integers within the chosen mantissa.
            assert d * u * v < 2**53
            dtype = 'f4' if d * u * v < 2**24 else 'f8'
            cap = isqrt(n * m) // 2
            if not bounded_pairs(a.astype(dtype), b.astype(dtype), cap, same=i == j):
                raise ValueError(f'Excess signed product in norm classes {n} and {m}')
            checked += len(a) * (len(a) - 1) // 2 if i == j else len(a) * len(b)
    assert checked == len(x) * (len(x) - 1) // 2
    return d, len(x), checked


if __name__ == '__main__':
    if len(sys.argv) == 1:
        raise SystemExit('Pass one or more integer or quadratic witness NPZ paths')
    for filename in sys.argv[1:]:
        print(Path(filename).name, *verify(filename), flush=True)
