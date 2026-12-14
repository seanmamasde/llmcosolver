"""Blockwise exact signed pair checks for the explicit kissing witnesses through 41D."""
from math import isqrt
from pathlib import Path
import sys

import numpy as np
from extremal.exact import psd_rank


def verify(path):
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    with np.load(path, allow_pickle=False) as z:
        d = int(z['dimension'])
        if d > 41:
            raise ValueError('Use the separate construction notes for dimensions above 41')
        x, g = z['points'], z['metric']
    assert 1 <= d <= 41 and x.shape[1] == d and g.shape == (d, d)
    assert x.dtype.kind == g.dtype.kind == 'i'
    assert -1000 <= x.min() and x.max() <= 1000 and -100 <= g.min() and g.max() <= 100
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
        raise SystemExit('Pass one or more explicit witness NPZ paths through dimension 41')
    for filename in sys.argv[1:]:
        print(Path(filename).name, *verify(filename), flush=True)
