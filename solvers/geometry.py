"""Exact Gram extensions and geometric equivalence keys for witness enumeration."""

from fractions import Fraction
from itertools import product
from math import factorial

import pynauty

from extremal.exact import Quadratic, angle, sign


def inverse(value):
    return (
        value.coerce(1) / value if isinstance(value, Quadratic) else Fraction(1) / value
    )


def basis_inverse(gram):
    """Select an independent principal basis using exact positive Schur pivots."""
    basis, inv = [], []
    for i in range(len(gram)):
        cross = [gram[j][i] for j in basis]
        weights = [sum(a * b for a, b in zip(row, cross)) for row in inv]
        residual = gram[i][i] - sum(a * b for a, b in zip(cross, weights))
        if sign(residual) < 0:
            raise ValueError("indefinite parent Gram matrix")
        if sign(residual) == 0:
            continue
        reciprocal = inverse(residual)
        inv = [
            [v + weights[j] * weights[k] * reciprocal for k, v in enumerate(row)]
            + [-weights[j] * reciprocal]
            for j, row in enumerate(inv)
        ]
        inv.append([-v * reciprocal for v in weights] + [reciprocal])
        basis.append(i)
    return basis, inv


def seidel_gram(seidel, alpha):
    return [
        [Fraction(1) if i == j else alpha * int(value) for j, value in enumerate(row)]
        for i, row in enumerate(seidel)
    ]


def seidel_extensions(seidel, alpha, dimension):
    """All feasible one-line extensions, fixing the new line's orientation.

    The basis is selected separately from EACH parent. Correlations to dependent
    parent lines are inferred exactly, so this does not condition the census on
    one externally chosen basis or on one known construction.
    """
    gram = seidel_gram(seidel, alpha)
    basis, inv = basis_inverse(gram)
    rank = len(basis)
    for signs in product((-1, 1), repeat=rank - 1):
        cross = [alpha] + [alpha * s for s in signs]
        weights = [sum(a * b for a, b in zip(row, cross)) for row in inv]
        residual = Fraction(1) - sum(a * b for a, b in zip(cross, weights))
        residual_sign = sign(residual)
        if residual_sign < 0 or (residual_sign > 0 and rank == dimension):
            continue
        row = []
        for i in range(len(gram)):
            value = sum(weights[j] * gram[b][i] for j, b in enumerate(basis))
            if not (value - alpha):
                row.append(1)
            elif not (value + alpha):
                row.append(-1)
            else:
                break
        else:
            yield (
                [list(old) + [s] for old, s in zip(seidel, row)] + [row + [0]],
                rank + (residual_sign > 0),
            )


def seidel_graph(seidel):
    """Faithful 3N-vertex two-colored graph for switching/permutation equivalence."""
    n = len(seidel)
    adjacency = {i: set() for i in range(3 * n)}

    def edge(a, b):
        adjacency[a].add(b)
        adjacency[b].add(a)

    for i in range(n):
        edge(i, n + 2 * i)
        edge(i, n + 2 * i + 1)
        for j in range(i):
            for orientation in (0, 1):
                other = orientation if seidel[i][j] == 1 else 1 - orientation
                edge(n + 2 * i + orientation, n + 2 * j + other)
    return pynauty.Graph(
        3 * n,
        adjacency_dict={i: sorted(v) for i, v in adjacency.items()},
        vertex_coloring=[set(range(n)), set(range(n, 3 * n))],
    )


def seidel_key(seidel):
    return pynauty.certificate(seidel_graph(seidel))


def labelled_seidel_count(seidel):
    """Exact orbit size; these presentations are augmentation, not new geometry."""
    from sympy.combinatorics import Permutation, PermutationGroup

    generators = pynauty.autgrp(seidel_graph(seidel))[0]
    group_order = int(PermutationGroup([Permutation(p) for p in generators]).order())
    n = len(seidel)
    return (2**n * factorial(n)) // group_order


def gram_key(gram):
    """Faithful layered edge-color encoding; point signs are NOT switchable.

    A point has one uniquely colored copy per retained inner-product value.
    Linking each copy to its point enforces the same permutation in every layer.
    The omitted value is recovered as the complement. This uses O(N*|A|)
    vertices instead of one extra vertex per pair.
    """
    n = len(gram)
    palette = sorted({gram[i][j] for i in range(n) for j in range(i)})
    counts = {value: 0 for value in palette}
    for i in range(n):
        for j in range(i):
            counts[gram[i][j]] += 1
    omitted = (
        max(palette, key=lambda value: (counts[value], value)) if palette else None
    )
    retained = [value for value in palette if value != omitted]
    colors = (
        [set(range(i * n, (i + 1) * n)) for i in range(len(retained) + 1)] if n else []
    )
    adjacency = {i: set() for i in range(n * (len(retained) + 1))}

    def edge(i, j):
        adjacency[i].add(j)
        adjacency[j].add(i)

    for layer, value in enumerate(retained, 1):
        for i in range(n):
            edge(i, layer * n + i)
            for j in range(i):
                if gram[i][j] == value:
                    edge(layer * n + i, layer * n + j)
    graph = pynauty.Graph(
        len(adjacency),
        adjacency_dict={i: sorted(v) for i, v in adjacency.items()},
        vertex_coloring=colors,
    )
    return tuple(palette), omitted, pynauty.certificate(graph)


def parse_alpha(text):
    if text.startswith("1/sqrt(") and text.endswith(")"):
        spec = {"inverse_sqrt": int(text[7:-1])}
    else:
        spec = str(Fraction(text))
    value = angle(spec)
    if sign(value) <= 0:
        raise ValueError("the Seidel census requires 0 < alpha < 1")
    return spec, value
