"""Decode the shared P48p shell and audit signed owner selections in dimensions 49-59."""
import hashlib
from pathlib import Path
import sys

import numpy as np


LINES = 26_208_000
SHELL_SHA256 = 'a4492966fd4ae61fcc1b1b1caa8cc1968560cd74586d68ddc220fe664b6f7a28'


def shell(path):
    """Return a single representative per antipodal pair, sorted by its 48 raw bytes."""
    if not __debug__:
        raise RuntimeError('Checking the shell requires Python assertions')
    with np.load(path, allow_pickle=False) as z:
        g, a, reps = z['gram'], z['action'], z['representatives']
    assert reps.dtype == np.int8 and a.shape == g.shape == (48, 48)
    assert np.array_equal(a @ g @ a.T, g)
    identity = np.eye(48, dtype='i8')
    power = identity
    powers = []
    for _ in range(22):
        power = power @ a
        assert 48 * 128 * int(abs(power).max()) < 2**24
        powers.append(power.astype('f4'))
    assert np.array_equal(power @ a, identity)
    out = np.empty((LINES, 48), dtype='i1')
    end = 0
    for start in range(0, len(reps), 8192):
        x = reps[start:start + 8192].astype('i8')
        assert (((x @ g) * x).sum(1) == 6).all()
        out[end:end + len(x)] = x
        end += len(x)
        moving = x[(x @ a != x).any(1)].astype('f4')
        for matrix in powers:
            # The bound on the powers makes every integer partial sum exact.
            y = moving @ matrix
            y *= np.sign(y[np.arange(len(y)), (y != 0).argmax(1)])[:, None]
            assert (abs(y) < 128).all()
            out[end:end + len(y)] = y
            end += len(y)
    assert end == LINES
    out.view('V48').ravel().sort()
    assert hashlib.sha256(out).hexdigest() == SHELL_SHA256
    return out, g


def signed_ids(lines, rows):
    """Even IDs denote the stored orientation. Odd IDs denote its negative."""
    if not len(rows):
        return np.empty(0, dtype='i8')
    assert (abs(rows.astype('i8')) < 128).all()
    sign = np.sign(rows[np.arange(len(rows)), (rows != 0).argmax(1)])
    assert sign.all()
    keys = np.ascontiguousarray(rows * sign[:, None], dtype='i1').view('V48').ravel()
    bank = lines.view('V48').ravel()
    idx = np.searchsorted(bank, keys)
    assert (idx < LINES).all() and np.array_equal(bank[idx], keys)
    return 2 * idx + (sign < 0)


def owners(z, g):
    """Yield signed heads for each tail line in its stored order."""
    if 'owners' in z:
        points, labels = z['owners'], z['labels']
        assert len(points) == len(labels) and set(labels.tolist()) == set(range(len(z['tail_lines'])))
        for i in range(len(z['tail_lines'])):
            yield points[labels == i]
    else:
        local, matrices = z['local'], z['transforms'].astype('i8')
        bits = np.unpackbits(z['selected'], axis=1, bitorder='little')
        assert len(bits) == len(matrices) == len(z['lines']) and not bits[:, len(local):].any()
        for mask, matrix in zip(bits, matrices):
            assert np.array_equal(matrix @ g @ matrix.T, g)
            yield local[mask[:len(local)].astype(bool)] @ matrix


def check_class(x, g):
    # On the same side over the same tail line, the head product must be at most two.
    x = x.astype('i8')
    y = x @ g
    assert len(x) and ((x * y).sum(1) == 6).all()
    assert 48 * int(abs(x).max()) * int(abs(y).max()) < 2**24
    a, b = x.astype('f4'), y.astype('f4')
    for i in range(0, len(a), 512):
        dots = a[i:i + 512] @ b[i:].T
        np.fill_diagonal(dots, 0)
        assert dots.max() <= 2


def partition(z, lines, g):
    """Map each signed shell position to -1 (equator), -2 (retired) or its tail-line ID."""
    slots = np.full(2 * LINES, -1, dtype='i2')
    if 'local' in z:
        mask = np.unpackbits(z['selected'], axis=1, bitorder='little')[:, :len(z['local'])]
        # All lines use subsets of one class, carried across by verified isometries.
        check_class(z['local'][mask.any(0)], g)
        slots[signed_ids(lines, z['retired'])] = -2
    total = 0
    for i, x in enumerate(owners(z, g)):
        ids = signed_ids(lines, x)
        assert len(np.unique(ids)) == len(x) and (slots[ids] == -1).all()
        if 'owners' in z:
            check_class(x, g)
        slots[ids] = i
        total += len(x)
    if 'reserved' in z:
        assert (slots[signed_ids(lines, z['reserved'])] < 0).all()
    assert int((slots >= 0).sum()) == total
    return slots


def count(z, slots):
    if 'tail_lines' in z:
        tails = z['tail_lines'].astype('i8')
        dots = tails @ z['tail_metric'] @ tails.T
        assert (dots.diagonal() == 2).all()
        np.fill_diagonal(dots, 0)
        assert (abs(dots) <= 1).all()
        extra = 2 * len(tails)
    else:
        extra = len(z['pure'])
        for name in ('minuscule', 'tetrahedral', 'cube', 'weighted'):
            if name + '_head' in z:
                assert len(z[name + '_head']) == len(z[name + '_z'])
                extra += len(z[name + '_head'])
    n = int((slots == -1).sum()) + 2 * int((slots >= 0).sum()) + extra
    assert n == int(z['count'])
    return n


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Pass paths to d49.npz through d59.npz, with p48.npz beside them')
    lines, g = shell(Path(sys.argv[1]).with_name('p48.npz'))
    for path in sys.argv[1:]:
        with np.load(path, allow_pickle=False) as z:
            slots = partition(z, lines, g)
            print(path, count(z, slots), 'points', flush=True)
