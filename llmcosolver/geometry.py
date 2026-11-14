"""Exact line switching/permutation keys; canonicalization is an optional feature."""

from functools import lru_cache


def seidel_graph(seidel):
    import pynauty

    n = len(seidel)
    adjacency = {i: set() for i in range(3*n)}

    def edge(a, b):
        adjacency[a].add(b)
        adjacency[b].add(a)

    for i in range(n):
        edge(i, n+2*i)
        edge(i, n+2*i+1)
        for j in range(i):
            for orientation in (0, 1):
                other = orientation if seidel[i][j] == 1 else 1-orientation
                edge(n+2*i+orientation, n+2*j+other)
    return pynauty.Graph(3*n, adjacency_dict={i: sorted(v) for i,v in adjacency.items()},
                         vertex_coloring=[set(range(n)), set(range(n,3*n))])


@lru_cache(maxsize=512)
def _seidel_key(matrix):
    import pynauty

    return pynauty.certificate(seidel_graph(matrix))


def seidel_key(seidel):
    return _seidel_key(tuple(tuple(row) for row in seidel))
