"""Optional native exact row extension and canonical-parent augmentation."""

import ctypes
from fractions import Fraction
from functools import lru_cache
from math import lcm
from pathlib import Path

import pynauty

from geometry import basis_inverse, seidel_extensions, seidel_gram, seidel_graph


@lru_cache(maxsize=1)
def native_library():
    path = Path(__file__).parent / "native/build/libseidel.so"
    if not path.exists():
        raise RuntimeError("build solvers/native before using the long-run collector")
    library = ctypes.CDLL(str(path))
    library.seidel_rows.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
    ]
    library.seidel_rows.restype = ctypes.c_int
    library.seidel_rows_sampled.argtypes = [
        *library.seidel_rows.argtypes[:6], ctypes.c_uint64, ctypes.c_int,
        *library.seidel_rows.argtypes[6:],
    ]
    library.seidel_rows_sampled.restype = ctypes.c_int
    return library


def extensions(seidel, alpha, dimension, *, samples=None, seed=0):
    """Exact feasible extensions; samples limits coverage, never feasibility."""
    if samples is not None and (samples < 1 or samples > 1000000):
        raise ValueError("sample count must be in 1..1000000")
    if not isinstance(alpha, Fraction):
        if samples is not None:
            yield from sampled_reference(seidel, alpha, dimension, samples, seed)
            return
        yield from seidel_extensions(seidel, alpha, dimension)
        return
    gram = seidel_gram(seidel, alpha)
    basis, inv = basis_inverse(gram)
    r, n = len(basis), len(seidel)
    if r > (62 if samples is not None else 20):
        if samples is not None:
            yield from sampled_reference(seidel, alpha, dimension, samples, seed)
            return
        yield from seidel_extensions(seidel, alpha, dimension)
        return
    # residual = 1 - s' A s; dependent correlation / alpha = B s.
    a = [alpha * alpha * x for row in inv for x in row]
    b = [sum(gram[i][basis[k]] * inv[k][j] for k in range(r))
         for i in range(n) for j in range(r)]
    scale = lcm(*(x.denominator for x in a + b))
    integers = [int(x * scale) for x in a + b]
    if scale >= 2**63 or any(abs(x) >= 2**63 for x in integers):
        if samples is not None:
            yield from sampled_reference(seidel, alpha, dimension, samples, seed)
            return
        yield from seidel_extensions(seidel, alpha, dimension)
        return
    array = (ctypes.c_int64 * len(integers))(*integers)
    b_pointer = ctypes.cast(ctypes.byref(array, 8*r*r), ctypes.POINTER(ctypes.c_int64))
    capacity = min(1 << (r - 1), samples) if samples is not None else 1 << (r - 1)
    rows = (ctypes.c_int8 * (capacity*n))()
    ranks = (ctypes.c_int8 * capacity)()
    if samples is None:
        count = native_library().seidel_rows(n, r, dimension, scale, array, b_pointer, rows, ranks)
    else:
        count = native_library().seidel_rows_sampled(
            n, r, dimension, scale, array, b_pointer, seed, capacity, rows, ranks)
    if count < 0:
        raise RuntimeError("native Schur extension rejected its input")
    for index in range(count):
        row = list(rows[index*n:(index+1)*n])
        yield [old + [s] for old, s in zip(seidel, row)] + [row + [0]], int(ranks[index])


def sampled_reference(seidel, alpha, dimension, samples, seed):
    """Bounded exact fallback for large coefficients and quadratic angles."""
    from extremal.exact import sign
    gram = seidel_gram(seidel, alpha)
    basis, inv = basis_inverse(gram)
    r = len(basis)
    mask = (1 << (r-1))-1
    seed &= (1 << 64)-1
    step = (((seed ^ (seed >> 29))*0x9e3779b97f4a7c15) & ((1 << 64)-1)) | 1
    start = seed ^ (seed >> 17)
    for k in range(min(samples, mask+1)):
        bits = (start+k*step) & mask
        cross = [alpha] + [alpha*(1 if bits >> j & 1 else -1) for j in range(r-1)]
        weights = [sum(a*b for a, b in zip(row, cross)) for row in inv]
        residual = sign(1-sum(a*b for a, b in zip(cross, weights)))
        if residual < 0 or residual > 0 and r == dimension:
            continue
        row = []
        for i in range(len(gram)):
            value = sum(weights[j]*gram[b][i] for j, b in enumerate(basis))
            if value == alpha:
                row.append(1)
            elif value == -alpha:
                row.append(-1)
            else:
                break
        else:
            yield [old+[s] for old, s in zip(seidel, row)] + [row+[0]], r+(residual > 0)


def canonical_child_key(seidel):
    """Retain a child iff its added line is in the canonical deletion orbit.

    Every child class has a unique parent class obtained by deleting this orbit.
    Feasibility is hereditary, so generating all feasible parent classes preserves
    completeness. Certificates still remove repeated extensions within a parent.
    """
    graph = seidel_graph(seidel)
    canonical_first = pynauty.canon_label(graph)[0]
    orbits = pynauty.autgrp(graph)[3]
    if orbits[len(seidel)-1] != orbits[canonical_first]:
        return None
    return pynauty.certificate(graph)
