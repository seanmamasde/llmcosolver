# Reading the kissing-number witnesses

[Comparison table](../README.md#construction-results) · [Checksums](SHA256SUMS) · [Explicit pair checker](../verify_points.py) · [P48p decoder](../p48.py) · [Sources and notices](SOURCES.md)

The table links one result file per dimension. Use **Download raw file** on GitHub or a checkout of `main`. All numerical arrays use integer storage and load with `numpy.load(path, allow_pickle=False)`. The examples below run from `examples/gemma4_kissing` after [installing the paired packages](../../../docs/inference.md#install-both-packages). No weights or training data are needed. Run large checks on a compute host with Python assertions enabled.

## Explicit points in dimensions 25 and 32-41

Open the dimension file directly. For instance, to inspect the 32D construction, run

```bash
python - <<'PY'
import numpy as np
with np.load('witnesses/d32.npz', allow_pickle=False) as f:
    print(f['points'].shape, f['metric'].shape, int(f['dimension']))
PY
```

Expect `(353024, 32) (32, 32) 32`. For integer rows $x,y$ and matrix `metric` $G$, use $t=xGy^T$, $a=xGx^T$ and $b=yGy^T$. Each vector must have positive squared norm. Every distinct pair must satisfy $t\le0$ or $4t^2\le ab$. This is the signed cosine test, so opposite vectors remain distinct.

```bash
(cd witnesses && sha256sum -c SHA256SUMS)
python verify_points.py witnesses/d25.npz witnesses/d33.npz witnesses/d39.npz
```

The first command checks all files against the release hashes. The second checks every pair for each supplied file and prints the filename, dimension, number of points and pair count. The checker works in blocks and bounds integer partial sums before matrix multiplication. Checking the 41D file requires more than a trillion pair comparisons. For 39D, normalize the 447,764 rows of squared norm 32 and the 393,216 rows of squared norm 1,440 separately.

### Wide integer points

`d25.npz` stores 197,600 directions. Its `points` array has shape `(197600, 25, 4)` and signed 64-bit entries. Each coordinate has four signed digits in order of increasing significance. The value is $\sum_{k=0}^3 p_k 2^{62k}$. Nonzero digits share one sign. `metric` is the identity. The same loader handles ordinary integer matrices.

```python
import numpy as np
from extremal.certificates import unpack_points

with np.load('witnesses/d25.npz', allow_pickle=False) as z:
    points = unpack_points(z['points'])
    assert points.shape == (197600, 25)
```

The wide checker uses integer bounds for scaled coordinates. It checks close pairs with Python integers, including any equality that the bounds leave undecided. The file contains no pickled objects. No conversion step is needed.

### Quadratic points

`d33.npz` stores `dimension`, `a`, `b` and `r`. Each point is a row of $a+b\sqrt{r}$ with $r=2$. Both coefficient matrices have shape `(375736, 33)`. Squared norms are exactly 128. The checker bounds the sign of each quadratic expression using its algebraic conjugate. It preserves the equality case exactly.

## Dimensions 49-59

Download [p48.npz](p48.npz) once together with any desired dimension files. The shared file gives the positive definite Gram matrix $G$ of the [P48p lattice](https://www.math.rwth-aachen.de/~Gabriele.Nebe/LATTICES/P48p.html), representatives of its minimal lines under an order-23 action, and the action matrix. The orbit expansion produces 26,208,000 lines, or 52,416,000 signed points. The two signs of a line may have different assignments.

```bash
python p48.py witnesses/d49.npz witnesses/d59.npz
```

The decoder checks the expanded shell hash, isometries, signed membership, assignment uniqueness, within-class head products and point counts. It uses several GB of RAM. It does not repeat the complete proof for the exceptional tail layers. The mathematical inputs for those layers are included in the dimension files.

### Reconstructing the points

Use the metric $G$ on the first 48 coordinates. `shell` in [p48.py](../p48.py) returns the representative rows and $G$. A signed ID $2i$ represents row $i$, and $2i+1$ represents its negative. For a dimension file `z`, `partition(z, lines, g)` assigns every signed row $x$ to one of the following cases. The rows satisfy $xGx^T=6$.

- `-1` contributes the equatorial point $(x/\sqrt6,0)$.
- `-2` retires the point and contributes nothing.
- A nonnegative label $i$ replaces the point with the two unit vectors $(x/\sqrt8,\pm u_i/2)$, using the unit tail direction $u_i$ below.

For **49-53**, the arrays `owners` and `labels` specify the replacements directly. Normalize each `tail_lines` row in `tail_metric` to obtain $u_i$. Add both signs of every unit tail direction with zero head.

For **54-59**, `selected` is a little-endian packed mask per line. Only rows used by at least one mask are stored in `local`. The two signs of a tail line share one stored representative. Multiply each selected row of `local` on the right by `transforms[i]`. The result is the signed owner for line $i$. `retired` gives the additional deletions. `reserved` lists heads excluded from ordinary ownership. The tail with index `lines[i]` is the corresponding row of $(a+b\sqrt r)/\sqrt n$ in the diagonal metric `w`. The 54D and 55D tails live in six- and seven-dimensional subspaces of eight stored coordinates. Every row of `pure` contributes its normalized direction with a zero head.

Each extra family `minuscule`, `tetrahedral`, `cube` or `weighted` contributes one point per paired row $h,z$ in its `_head` and `_z` arrays. Interpret `_b` as a numerator and denominator giving $B$. Set $A=1-B\lVert z\rVert^2$ using the tail metric. The point is $(\sqrt{A/6}\,h,\sqrt B\,z)$. Where available, `_a` records $A$ explicitly in the same fraction format. These formulas also specify the points without any rounding.

The number of points is the shell size plus the number of signed owners, minus the number of additional retirements, plus all pure and extra-family rows. This representation permits verification and reconstruction without storing a dense 57-million-row matrix.
