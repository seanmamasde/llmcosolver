# Exact witness solvers

These tools collect primary witnesses, not repair trajectories. Global research
targets remain r3(n), K(d), and N(d). Solver restrictions are explicit, and a
restricted optimum is never silently relabelled a global optimum.

## Setup

Install the sibling extremal package and the CPU dependencies, then build the
Salem and geometric C++ engines. From this directory:

```bash
pip install -e ../../extremal -r requirements.txt
cmake -S salem_spencer -B salem_spencer/build -DCMAKE_BUILD_TYPE=Release
cmake --build salem_spencer/build -j4
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j4
python -m pytest tests -q
```

The geometric algorithms combine Python exact arithmetic, native integer kernels,
and nauty canonicalization. The persistent runner requires Linux. No GPU or model
is needed.

## One command, explicit problem parameters

```bash
python census.py --problem salem_spencer --n 25 --threads 4 --out results/ss25
python census.py --problem equiangular_lines --dimension 5 --alpha 1/3 --out results/lines5
python census.py --problem equiangular_lines --dimension 3 --alpha '1/sqrt(5)' --out results/lines3
python census.py --problem kissing_number --dimension 5 --pool norm4 --out results/kissing5
python census.py --problem kissing_number --dimension 2 --pool construction --out results/kissing2
```

`--seconds` bounds search time (0 means no time limit). An interrupted or capped
search reports incomplete enumeration. In the original `census.py` interface,
equiangular runs can use `--resume`; completed parents and the partial next level
are saved. Its other solvers restart in a new output directory. The persistent
native runner below also resumes kissing searches.
`run_pilot.py --out results/pilot --workers 4 --seconds 120`
runs a bounded grid; `--background` detaches it on a persistent CPU host.
Seidel time/state checks occur between complete parents, so one parent can overshoot
these cooperative limits. The pilot adds an outer wall-clock deadline. Witness
export caps mark the stored census incomplete even if the search itself finished.

`sample_kissing3.py --out results/sampled_k3.jsonl.gz --count 1000` generates exact
globally optimal 12-point rational Gram matrices. Distinct inner-product multisets
certify pairwise noncongruence; this samples a continuous family rather than
enumerating all configurations or adding dimensional coverage.

`import_salem.py --parquet PATH --out results/salem_gt` converts the existing
115-instance witness table without rerunning its expensive search. It checks
feasibility and published optimal cardinality; it does not reprove completeness
of the supplied collection.

After the pilot, `export_primary.py --pilot results/pilot --out results/primary`
exports globally optimal or published-best witnesses, with duplicates removed
within each dimension. Restricted optima below the global best-known size stay
in the census outputs. The export reports geometry classes across dimensions,
so an embedded plateau is not counted as a new geometric object.

## Persistent multi-day collection

### Continuous continuation and higher-dimensional searches

```bash
python run_continuous.py \
  --source results/long_collection_20261005_native_v1 \
  --primary results/primary_witnesses_20261005 \
  --primary results/sampled_k3_1000.jsonl.gz \
  --seed-source results/witness_pilot_20261005_v2 \
  --out results/continuous --detach
python run_continuous.py --out results/continuous --status
```

The default is **no overall time limit** (`--hours 0`). A separate controller
directory records the continuation, while old native checkpoints and frontier
databases are resumed in place. It holds the old run's owner lock, so an old
`run_long.py` owner cannot simultaneously modify those cases. Completed proofs
are reused. A SIGTERM to the PID in the new `run.json` checkpoints owned workers,
then performs a final join. To resume, repeat the original command with `--resume`;
source/configuration identity must match. `--retry-failed` explicitly retries
entries that failed three times. SSH/tmux lifetime does not own a detached run.
Classifiers use WAL transactions and cooperative SIGTERM handling to commit their
last complete cursor. Old hot rollback journals are recovered under the collector
lock before continuation/final joining, including after a forcibly killed writer.

To freeze EQL while continuing kissing, atomically write `control.json` in the
controller output with `{"paused_kinds": ["equiangular", "lines"]}`. The owner
cooperatively stops those workers and retains their checkpoints as paused entries.
Kissing and periodic archive joining continue. Clearing the list resumes paused
entries. Freeze/export a joined snapshot after all selected workers have exited.

`continuous_grid.json` adds norm4 kissing pools for d9..12 (up to7,944 candidates)
and seeded EQL searches for alpha1/5 in d12..22 and alpha1/7 in d12..18. It also:

- Continues every unfinished legacy Seidel census from its transactional frontier.
- Continues kissing maximum proofs from their v1 DFS checkpoints. A stronger
  `warm.txt` is exactly checked even on resume and tightens pruning without
  restarting the old DFS or changing any candidate IDs/graph bytes.
- Repairs norm4 weight-four support packings, with disjoint triples certifying
  pairwise support intersections of at most two. This supplies the126-point E7
  seed in the old d7 pool,240-point E8 seed, and larger-dimensional warm starts.
- Automatically starts target shards at the strongest verified pool size,
  including previously unenumerated maxima such as29/60. If a better size appears,
  lower targets checkpoint and become superseded; their existing raw data survives.
- Classifies current-size targets and new maximum incumbents. Old lower-target
  streams and their classification cursors are retained for later archival work,
  rather than spending the new run generating millions more106-point cliques.
  `classification_caught_up` refers to the selected target threshold;
  `all_raw_classification_caught_up` states whether every old stream is classified.
- Starts EQL repair from existing exact witnesses and verified hyperplane cuts of
  the existing276-line construction. It deletes subsets and tries exact Schur
  extensions. Above the small exhaustive regime, bounded seeded sign-pattern
  sampling limits work per move; every accepted extension remains exact.

Seeded/block repair is explicitly **not exhaustive**. It cannot prove absence
of larger configurations. Native sampling supports ranks through62 when the
checked integer coefficients fit int64, with an exact bounded Python fallback.
The native clique graph limit is16,384 candidates. Raising d or copy count still
requires a pool fitting that bound; there is no claim of unrestricted coverage.

The controller defaults to24 single-CPU slots,300-second slices,128GiB disk and
16GiB available-memory reserves,24GiB per resumed Seidel DB,256MiB raw output per
target stream, and at most4GiB additional classification DB growth per pool.
Repair reservoirs hold at most512 near-best classes each. Low resources pause
bulk census/enumeration/classification and merge jobs; bounded repair and maximum
proofs can continue. At critically low resources all new launches pause, with a
persistent heartbeat. Resource limits do not delete historical witnesses.

Every1800seconds and on graceful shutdown, `merge_collection.py` joins existing
and newly collected best witnesses by exact Gram/Seidel classes. The archive keeps
source provenance and retains older imported witnesses internally. Exports are:

- `joined/{kissing_number,equiangular_lines}/witnesses.jsonl.gz`: best collected
  size per dimension, directly usable with `extremal.load_witnesses`; inspect
  `global_status` because a feasible best is not necessarily globally optimal.
- `joined/fixed_angle_best.jsonl.gz`: best at each EQL `(dimension, alpha)`.
- `joined/pool_best.jsonl.gz`: best for each exact finite kissing pool.
- `joined/archive.sqlite`: transactional deduplicated archive and provenance.
- `joined/source_catalog.json`: all source case summaries and bulk DB locations.

The merger reads full maximum layers from completed databases, not just64-row
preview files. Large partial lower-cardinality censuses and unclassified raw
cliques remain in their original databases/streams rather than being copied into
the compact best-witness archive. Joining is incremental and idempotent; each
export file is atomically replaced. The SQLite archive is authoritative if a
process dies between exports. A final merge return code is recorded in `run.json`.
Joined summaries include per-scope counts and per-dimension size histograms, so
different angles or finite-pool maxima are not reported as one common cardinality.

### Fixed-duration collection

```bash
python run_long.py --out results/long --prepare-only
python run_long.py --out results/long --hours 72 --slots 28 --slice-seconds 300 --detach
```

`long_grid.json` specifies 31 fixed-angle equiangular instances in dimensions
1..14 and 19 kissing pools in dimensions 3..8. The small completed cases serve as
short baseline checks. There are 133 scheduled entries including maximum passes,
target-enumeration shards, and incremental classifiers; entries are not independent
geometry classes. Previously collected kissing dimensions 1 and 2 remain useful
alongside these new searches.

The default limits are 28 single-CPU child processes, a 72-hour overall deadline,
16 GiB per Seidel database, 2 GiB of raw output per native search/shard, and 100 GiB
of free filesystem space reserved. Classification uses a CPU slot too. Five-minute
time slices checkpoint and requeue unfinished searches, so expensive cases cannot
monopolize the whole grid. A cap stops that entry with an explicit partial status.
Completed entries are not rerun. The supervisor and workers are owned processes;
loss of the supervisor signals its children to checkpoint and exit.

Inspect `run.json` for the owner PID, deadline, commands, active PIDs and per-entry
state. Each entry has `process.log`; Seidel cases and native shards have live
`status.json`. Stop the owner with SIGTERM for a cooperative shutdown. Resume with:

```bash
python run_long.py --out results/long --resume --detach
# Explicitly add time to the original deadline when needed:
python run_long.py --out results/long --resume --extend-hours 24 --detach
```

Only one owner may use a run directory. Resume preserves the original deadline
unless explicitly extended. Capped entries remain capped in the supervisor; the
saved per-case command can be resumed directly with a larger resource limit and
`--resume` (add that flag if the saved command was the initial invocation).

### Equiangular frontier

```bash
python disk_census.py --dimension 9 --alpha 1/5 --workers 4 --seconds 3600 --out results/lines9
python disk_census.py --dimension 9 --alpha 1/5 --workers 4 --seconds 3600 --out results/lines9 --resume
```

`frontier.sqlite` stores packed Seidel matrices and exact canonical certificates.
A parent's generated children and completion marker commit in one transaction.
RAM holds only a bounded batch, rather than the whole next level. Canonical-parent
augmentation accepts an added line only in the canonical deletion orbit; all
feasible parent classes are still generated from the singleton.

For rational angles the native kernel evaluates integer-scaled Schur tests in
Gray-code order using signed 128-bit arithmetic. Coefficient ranges are checked
before entering C++; large coefficients and quadratic angles use the exact Python
reference. Time/storage checks occur between bounded batches of complete parents.
An interrupted batch can be replayed without dropping a branch.

### Kissing pools and clique search

- `norm2`: all signed weight-2 vectors, including the D3/D4/D5 constructions.
- `norm4`: signed coordinate axes of length 2 and all signed weight-4 vectors.
- `e8_cut`: E6/E7/E8 roots with an explicit positive diagonal metric for the cuts.
- Additional copies use exact rational, metric-preserving Householder reflections.
  The union preserves a common squared norm. Copies alone are isometric; only
  distinct verified Gram classes from the union count as added geometry coverage.

`pool.json.gz` contains the exact coordinates, metric and warm clique. Checked
integer matrix products build `graph.bin`; floating-point compatibility tests are
not used. A native coloring-bound maximum pass runs separately from enumeration
at the configured target, allowing collection before the finite optimum is proved.
Some baseline targets (26/60/106 for norm4 in dimensions 5/6/7) are deliberately
below the published global lower bounds and are labelled accordingly.

Target shards partition cliques by largest candidate ID modulo the shard count.
`checkpoint.bin` stores the exact graph, scope, DFS stack, color bounds and output
offset. It is atomically replaced after the raw output prefix is flushed and
synced. Resume truncates an uncommitted output tail and replays the saved stack.
The binary format is versioned for the Linux little-endian build used here.

`cliques.jsonl` preserves every emitted candidate subset or maximum-pass incumbent.
The classifier reads only committed prefixes, checks feasibility, and stores exact
point-permutation Gram classes in `classes.sqlite`. Its cursor and new classes
commit together. Classification can lag behind search; `raw_record_count`,
`classified_record_count` and `classification_caught_up` expose that difference.
Classifiers use a full scheduling time slice (up to one million records) and
commit every 128 records, rather than processing a small fixed batch each round.

### Search completeness versus exported previews

Both collectors keep their complete accumulated class data in SQLite and export
at most 64 representative witnesses to `witnesses.jsonl.gz` per snapshot. The JSONL
is a bounded preview, not the complete database. `output_capped` prevents a capped
preview from claiming complete enumeration. Native raw clique output remains
available even when classification is behind.

`optimality_proven`, `target_enumeration_complete`, fixed-angle
`search_enumeration_complete`, output completeness, and `global_status` are separate
claims. Exhausting all cliques of size 40 does not prove there is no clique of size
41. A pool optimum below the global bound is still a restricted result. In every
case `global_enumeration_complete` remains null.

`benchmark_collectors.py --out results/benchmark` compares the native kernels with
the Python reference, including process/checkpoint overhead for the clique solver.
The tests also cover exhaustive small graphs, shard union, known Seidel class
counts, real SIGKILL/replay, and owner-death checkpoint recovery.

## Output contract

Each instance produces `witnesses.jsonl.gz` and `summary.json`. JSONL contains:

1. `instance`: problem, mathematical parameters, solver restrictions and equivalence.
2. `witness`: exact solution, objective, global status and applicable class/rank data.
3. `summary`: achieved size, whether the restricted optimum is proved, whether
   enumeration is complete, stopping reason and counts.

Solutions are integer lists for Salem, `{seidel, alpha}` for equiangular lines
(equivalently `G = I + alpha*S`), and rational-string Gram matrices for kissing.
Ambient dimension and actual rank are separate. Formal geometric parameters
contain dimension; alpha/pool restrictions are `search_parameters`.

`globally_optimal` requires attaining a rigorous global upper bound.
`matches_published_lower_bound` is not a proof of optimality.
`enumeration_complete` always refers to the stated search scope. A null
`global_enumeration_complete` means no unrestricted census is claimed.

Equiangular output stores one representative per switching/permutation class;
the pilot additionally reports exact numbers of labelled presentations. Kissing
output stores candidate subsets and groups geometrically equivalent Gram matrices;
individual point-sign changes are not treated as equivalence. Presentation counts
are augmentation, not new geometric coverage.

## Algorithms and limits

- Salem uses the two-phase C++ DFS: prove the optimum, then enumerate equal-sized
  solutions. Labelled sets are the CLI default; reflection reduction is optional.
  JSONL is streamed, limits and cancellation are explicit, and the initial feasible
  incumbent is retained even in one-solution mode.
- Equiangular enumerates all feasible Seidel extensions at fixed (d, alpha).
  For each parent, it selects an independent rank-r basis and tries only the
  `2^(r-1)` oriented sign patterns against it. Exact projection and Schur residual
  determine the remaining correlations and rank. This includes rank < d systems
  and does not start from only one privileged known-answer basis.
- The 3N-vertex two-colored graph faithfully represents Seidel switching classes.
  Spectra alone are not used as canonical keys.
- Kissing is continuous in general. `norm4` is a finite coordinate pool containing
  `+/-2e_i` and every signed weight-4 vector; `construction` is a small exact
  construction pool. A coloring-bound clique solver proves their finite optima
  and enumerates all ties when it finishes. Neither exhausts unrestricted K(d).
- Highly symmetric global optima may have only one or a few inequivalent witnesses.
  Large presentation counts do not supply Salem-like independent coverage.

Sources:

- https://oeis.org/A003002/b003002.txt
- https://arxiv.org/abs/1703.02943
- https://arxiv.org/abs/1403.2155
- https://cohn.mit.edu/kissing-numbers/
