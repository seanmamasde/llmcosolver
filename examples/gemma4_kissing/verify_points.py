"""Exact signed pair checks for integer or quadratic kissing witnesses."""
from math import isqrt
from pathlib import Path
import sys

import numpy as np
from extremal import get_problem
from extremal.exact import psd_rank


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
            assert problem.verify(np.hstack((a, b)).tolist())
            return d, len(a), len(a) * (len(a) - 1) // 2
        if set(z.files) != {'dimension', 'points', 'metric'}:
            raise ValueError('expected explicit points or quadratic coordinates. Use p48.py for shell files')
        assert z['dimension'].dtype.kind == 'i'
        x, g = z['points'], z['metric']
    assert d >= 1 and x.ndim == 2 and len(x) and g.shape == (x.shape[1], x.shape[1])
    assert x.dtype.kind == g.dtype.kind == 'i'
    if (d > 41 or x.shape[1] != d or x.min() < -1000 or x.max() > 1000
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
            left, right = a.astype(dtype), b.astype(dtype)
            cap = isqrt(n * m) // 2
            for start in range(0, len(left), 2048):
                rows = left[start:start + 2048]
                for col in range(start if i == j else 0, len(right), 4096):
                    products = rows @ right[col:col + 4096].T
                    checked += products.size
                    if i == j and col == start:
                        np.fill_diagonal(products, 0)
                        checked -= len(rows) * (len(rows) + 1) // 2
                    if products.max() > cap:
                        raise ValueError(f'Excess signed product in norm classes {n} and {m}')
    assert checked == len(x) * (len(x) - 1) // 2
    return d, len(x), checked


if __name__ == '__main__':
    if len(sys.argv) == 1:
        raise SystemExit('Pass one or more integer or quadratic witness NPZ paths')
    for filename in sys.argv[1:]:
        print(Path(filename).name, *verify(filename), flush=True)
