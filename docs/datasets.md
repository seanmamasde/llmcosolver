# Datasets

The separate `training-data.tar.gz` contains the three primary Parquet tables,
`gemma4_ssset/`, `gemma4_equiangular/` and `gemma4_kissing/`. Extract it
outside Git and set `EXTREMAL_DATA_DIR` to the resulting `training-data/`.
The companion `extremal/docs/training-data.md` lists its exact contents;
`extremal/docs/training-data.sha256` pins every data file. The additional
collector outputs described below are historical or generated locally.

## Primary witnesses

The [exact solvers](../solvers/README.md) produce integer sets and exact Gram/Seidel
witnesses with explicit optimality and enumeration scope. Primary exports are in
each extremal problem's `data/witnesses/` directory:

| Problem | Parameters | Witness rows | Geometric classes across dimensions |
|---|---|---:|---:|
| Salem-Spencer | n=1..115 | 32,275 | Integer-labelled sets; reflection counts are separate |
| Kissing | d=1..8; sampled d=3 family | 1,008 | 1,008 |
| Equiangular | d=1..8 | 9 | 7 |

Kissing dimensions 5-7 attain published lower bounds; global optimality is open.
These counts describe collected witnesses, not all unrestricted configurations;
kissing problems can have continuous families. Permutations are not counted as
new geometric objects.
The additional 1,000 K(3)=12 witnesses are exact rational samples from one continuous
neighborhood. The training sampler balances n/dimension before selecting a row.
Bounded restricted-pool censuses remain under `solvers/results/`.

## Repair trajectories

| Dataset | Trajectories | Actions | Jammed roots requiring removals |
|---|---:|---:|---:|
| Kissing |4094|92054|4084|
| Equiangular primary |3281|9857|8|
| Equiangular rank-constrained supplement |2032|7643|466|

## Format

Generate a dataset with `scripts/collect_geometry.py --out datasets/NAME`.
Each directory contains compressed `pools/*.json.gz` specifications and
`shards/*.jsonl.gz` trajectories. Each record identifies its pool, family, split,
initial/target states and action sequence. Active shards use a `.partial` suffix.
Datasets are excluded from Git.

The collected data is staged in the sibling extremal checkout:

- `../extremal/extremal/problems/kissing_number/data/repairs/`
- `../extremal/extremal/problems/equiangular_lines/data/repairs/`
- `../extremal/extremal/problems/equiangular_lines/data/repairs_hard/`

## What these records establish

- Every pool item and teacher witness is exactly feasible in the specified metric.
- Every action/budget/state transition is replayed. Final targets strictly improve
  the starting cardinality; set-difference repair is shortest **to that witness**,
  not necessarily the shortest route to any improvement.
- Teacher status is feasible or matches a cited pool upper bound. No heuristic
  incumbent is promoted to an unrestricted global optimum.
- Proposals are historical/expert data (`on_policy=false`), suitable for imitation.

## Families and splits

- Kissing D-root families: train; E-root families: validation. Dimensions 3-8.
- Equiangular alpha1/3 parent families:train; Witt alpha1/5:validation;
  simplex alpha1/2:test. Primary dimensions2,6,7,23; supplement4/5.
- Pool augmentation uses exact rational metric-Householder transformations.
- The4D/5D supplement imposes rank limits on unions of16-line6D parent frames.
  It has exact6- and10-line teacher constructions and supplies genuine repair traps.

The primary line pools were mostly easy completion tasks; that limitation was
measured and motivated the separate hard supplement. Do not hide this distribution
by treating all5313 line trajectories as equally difficult.

Splits group parent construction ancestry before rotations, relabeling and repair.
There are only a few independent families, and shared small subconfigurations may
remain. These are **finite-pool pilot tasks**, not a complete sample of continuous
kissing configurations or all Seidel switching classes. Use separate held-out
families/dimensions and unrestricted Seidel experiments for stronger claims.

Formulas and mathematical source links are in the corresponding extremal problem
READMEs. Candidate-pool identities and off-policy labels are part of the data API.
