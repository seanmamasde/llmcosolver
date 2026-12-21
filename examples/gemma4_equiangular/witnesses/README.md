# Reading the line witnesses

[Comparison table](../README.md#construction-results) · [Checker](../verify_witness.py) · [SHA-256 manifest](SHA256SUMS)

Each `dN.npz` describes one set of real lines in at most N dimensions. The [55-68D starting systems](../COORDINATES.md) include Taylor embeddings at dimensions 55 through 66 and the plane systems in 67 and 68. Only dimensions with an increase over the historical comparison appear in the main table. The [second example in 68D](d68-extension.npz) preserves the order of the 344-line input followed by its four additions. Select **Download raw file** in GitHub or use a checkout of the review branch. No model, data token or original search log is required.

From the solver checkout with the [paired packages installed](../../../docs/inference.md#install-both-packages), run

```bash
cd examples/gemma4_equiangular
(cd witnesses && sha256sum -c SHA256SUMS)
python verify_witness.py witnesses/d67.npz witnesses/d68.npz witnesses/d68-extension.npz witnesses/d4708.npz
```

Expect 364, 378 and 348 lines at 1/9 followed by 2,510,859 at 1/65. The checksum command covers the whole directory. Use `python verify_witness.py witnesses/d*.npz` for every construction on a compute host. Leave Python assertions enabled.

## Explicit coordinates

Load with `numpy.load(path, allow_pickle=False)`. Each row of `points` represents one line. The inner product of rows $x,y$ is $xGy^T$ for the positive definite matrix `metric` $G$. The array `equations` gives independent linear constraints shared by every row. Its row count is the coordinate width minus `dimension`. This permits redundant coordinates, including the 71 columns for the 378-line example. The checker verifies the constraints, equal squared norms and every off-diagonal absolute product. The common absolute cosine is the reciprocal of `cosine_denominator`.

## Factored coordinates

The larger examples encode whole Walsh bases and the remaining rows separately. All choices needed to expand a file are stored in that file. The checker verifies the algebraic identities without forming a Gram matrix of millions of lines.

1. Unpack `phase_bits` along axis 1, least significant bit first. If the shape after unpacking is $j$ by $m$, set $s=\sqrt m$ and $F=1-2\,\mathrm{bits}$ using signed arithmetic. Append $j+1$ tag coordinates to each body of length $m$. The metric is Euclidean on the body and $sI$ on the tags. The body coordinate at index 0 equals the sum of the first $j$ tags, giving ambient dimension $m+j$.
2. For each phase $i$ and each integer $0\le t<m$, the body at index $u$ is $F_{iu}(-1)^{\mathrm{popcount}(t\,\&\,u)}$. Tag $i$ is 1, with all other tags zero. This gives $jm$ lines. The checker reconstructs each binary quadratic and verifies nonsingularity of the difference of every pair of polar forms. Consequently the cross-basis Walsh coefficients have absolute value $s$.
3. For each row of `body`, set only the final tag to 1. The checker uses the affine supports and Walsh transforms to verify all interactions with the bases and each other.
4. For each sign row $c$ of `pure_signs`, put $v=\sum_i c_i/(j+s)$. Use body $(sv,0,\ldots,0)$ and tags $(c_1-v,\ldots,c_j-v,1)$. These rational point coordinates need no rounding.

Every row has squared norm $m+s$, and different rows have absolute product $s$. The result has $jm$ plus the two remaining row counts at absolute cosine $1/(s+1)$. The construction builds on [quadratic forms and mutually unbiased bases](https://arxiv.org/html/1403.2155v3#S2). The linked files contain the actual project selections, including separate selections for dimensions which originally shared a larger construction recipe.
