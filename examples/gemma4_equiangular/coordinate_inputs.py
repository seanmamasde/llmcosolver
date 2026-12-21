"""Build the 55-68D coordinate starts in the witness format."""
from itertools import product
from pathlib import Path
import shutil
import sys

import numpy as np

from verify_witness import verify

HERE = Path(__file__).resolve().parent / 'witnesses'


def taylor():
    """Taylor's Hermitian unital at q=7 in integer metric coordinates."""
    a, b, t = np.array(list(product(range(7), repeat=3))).T
    u = (a[:, None] - a)**2 + (b[:, None] - b)**2
    v = t[:, None] - t + 2*(a[:, None]*b - b[:, None]*a)
    gram = np.ones((344, 344), dtype=np.int64)
    gram[0, 0] = 7
    gram[1:, 1:] = np.array([7, -1, -1, 1, -1, 1, 1])[(u*u + v*v) % 7]
    # These 43 columns give a basis. Certify the scaled inverse exactly.
    ids = [0] + [1 + 7*(7*i + int(i == 0)) + j for i in range(7) for j in range(6)]
    points = 2*gram[:, ids]
    basis = gram[np.ix_(ids, ids)]
    metric = np.rint(14*np.linalg.inv(basis)).astype(np.int64)
    if not (np.array_equal(basis @ metric, 14*np.eye(43, dtype=int))
            and np.array_equal(points @ metric @ points.T, 56*gram)
            and np.array_equal(gram @ gram, 56*gram)):
        raise ValueError('invalid Taylor basis')
    return points, metric


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    points, head = taylor()
    for d in range(55, 67):
        metric = 2*np.eye(d, dtype=np.int16)
        metric[:43, :43] = head
        np.savez_compressed(out / f'd{d}.npz', dimension=d, cosine_denominator=7,
                            metric=metric, points=np.pad(points, ((0, 0), (0, d-43))).astype('i2'),
                            equations=np.empty((0, d), dtype='i2'))
    for name in ('d68.npz', 'd68-parent.npz'):
        shutil.copyfile(HERE / name, out / name)
    with np.load(out / 'd68.npz', allow_pickle=False) as z:
        x = z['points']
        last = np.zeros((1, x.shape[1]), dtype='i2')
        last[0, -1] = 1
        np.savez_compressed(out / 'd67.npz', dimension=67, cosine_denominator=9,
                            metric=z['metric'], points=x[x[:, -1] == 0],
                            equations=np.vstack((z['equations'], last)))
    for path in sorted(out.glob('*.npz')):
        d, n, q = verify(path)
        if n != (344 if path.stem.endswith('parent') else {67: 364, 68: 378}.get(d, 344)):
            raise ValueError(f'unexpected count for {path}')
        print(path.name, d, n, q)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python coordinate_inputs.py NEW_DIRECTORY')
    build(Path(sys.argv[1]))
