# Jammed EQL continuation

The objective is to improve a configuration in the same dimension and at its
fixed exact angle, starting with no legal one-line extension. Capacity is96
lines. A root has no pending row, equals its incumbent, and is checked by exact
extension enumeration. Capacity truncation is not a mathematical jam.

`prepare_jammed_data.py` reuses complete verified lower-dimensional repair
trajectories, adds a geometry-disjoint train/validation split of the frozen d17
corpus, and places d18-20 paper configurations only in OOD. Lower-dimensional
scopes that have no strict repair witness are explicitly absent from the root
bank instead of being padded with easy nonjammed construction roots.

`prepare_open_sources.py` imports four57-line d18 GSY matrices and the72/90-line
Asche/Witt constructions from Lin-Yu Table2. Coordinate dot products, exact
PSD/rank and exhaustive one-line extension checks validate each start. Their
sizes certify existing lower bounds, not global optimality. There are four d18
geometries and one each in d19/d20; repeated seeds are not additional geometries.

The learned policy samples eight independent256-decision paths per root with
the same192-turn environment budget. A committed ADD, REMOVE, invalid action
or STOP spends a turn; PLUS/MINUS decisions also count toward the256-decision
limit but do not spend environment turns. Returns are improvement over the
root's best size, so removing and readding lines cannot farm reward.

After a completed group produces no improvement, its own verified teacher
path supplies a separate cross-entropy optimizer update. A timeout does not
trigger teaching as though it were a completed failure. Successful groups do
not request teachers. Teacher actions have no fabricated behavior probability
and never enter PPO; PPO sees only real sampled policy tokens. This is a
failure-gated imitation intervention, not the twin-critic TD3 algorithm.

`train_jammed.py` retains the parent's exact frozen SFT reference, RL adapter
and FP32 Adam state, but records a new data/prompt/evaluation identity and a new
W&B run. `migration.json` pins the parent checkpoint hash and round. Every20
new-curriculum rounds, fixed strict-jammed probes evaluate validation d14-17
and OOD d18-20. The search uses no teacher path. Set `force_kinds: []` for
policy-only proposed actions, retaining exact legality and forced-sign filling.

Probe targets are root_size+1. `jammed_improvement_fraction` records escape and
improvement; `published_lower_bound_improvements` records a verified size above
the referenced literature lower bound. Neither means a proof of optimality.
All attempted probes, including wall-time-truncated ones, enter anytime scores;
coverage and stopping reasons remain visible.

The compact observation writes each exact Seidel lower row as a '+'/'-' string.
It preserves every sign and point identity. Tokenizer preflight must pass at
the actual model context; no matrix truncation is allowed. Existing current
and candidate matrices are still verified with exact arithmetic.

CPU preparation and tests run on the designated compute host. The new runtime
and data live in separate worktrees/output directories; the prior run is
stopped cooperatively only after data and tests pass. Its datasets/checkpoints
remain intact. `run_jammed.py` owns the existing allocation, preserves the
deadline and refuses overlapping owners.

Validated preparation contains3855 strict-jammed training roots (2646 at d17),
429 validation roots covering d14-17, and six OOD source geometries at d18-20.
Every root was independently checked and all teacher paths replayed. A second
full switching-class audit found zero root-geometry overlap between training
and validation/OOD, beyond the source-witness split checks. The full remote
test suite passed229 tests with one existing skip. Twelve high-dimensional
REMOVE neighborhoods also matched the independent legacy extension engine's
complete candidate sets exactly. Runtime result files remain outside Git.

The deployed continuation preserved its parent round155/Adam447 state bitwise
through the initial probe. The first new round used16 strict-jammed roots:
ten improved and six failed groups supplied106 same-root teacher actions.
Two PPO updates used12914 policy tokens each; the separate CE update used734
imitation tokens and no policy tokens. Adam advanced to450 and all410 adapter
tensors changed, remaining finite FP32. The initial OOD probe made no
lower-bound improvement in its12 attempts across six source geometries;
this is a baseline, not a claim of improved generalization.

For a user-requested fresh SFT/RL restart, `jammed_pipeline.py --root <run>`
owns the same allocation and runs the existing supervised trainer first.
The SFT loader checks separate action hashes, and `evaluation_splits` can be
`["validation"]` because open-dimensional OOD roots have no teacher labels.
Only a completed SFT checkpoint and saved adapter can initialize the next
stage. The adapter checksum is pinned, merged into a new frozen reference,
and fresh RL adapter/Adam state starts at round0. Recovery within either stage
loads only that stage's own checkpoint. Earlier continuation runs stay intact.

`health_jammed.py --root <run> --wait --loop` performs one inspection each hour
through the allocation deadline. It records stage progress, GPU and allocation
status, disk reserve, failures, finite metrics and strict-jammed teacher/PPO
contracts. A filesystem-event waiter can deliver each saved report for agent
review. `STOP_MONITOR` cancels monitoring; stage stop markers remain separate.
Fresh-pipeline, action-hash and hourly-health regressions passed in the full
233-test CPU suite (one existing skip).

## Saved OOD expansion for the next process start

The user requested that future restarts/resumes evaluate all additional exact
starts saved in `datasets/ood_probe_20261102/`. Merge its `config.fragment.json`
into a replacement config. The active run's on-disk config already contains
this pinned `probe_revision` pointer; its running processes retain their loaded
probe configuration until the next process start.

The revision retains all original 60 cases and appends 40 OOD cases. OOD then
contains 26 distinct geometries (16 in d18, five in d19, five in d20), each with
two seeds, for 52 OOD attempts and 100 total probe cases. Every added witness
has exact full rank and no legal one-line extension. Each case retains 150
seconds; the overall probe cap is 2400 seconds and the interval remains 20
rounds. With eight workers, each receives 12 or 13 cases.

`jammed_probe_revision.py` verifies the pinned artifact, original cases and
runtime transition. Resume permits only that explicitly pinned runtime change;
all other training identity fields, weights, Adam state and round counters are
preserved. Prior probe manifests/enablement are archived under `probes/revisions/`.
The first resume applying this revision runs an expanded baseline probe before
further optimization. Subsequent resumes use the saved expanded evaluation
state normally. A fresh run using the fragment also starts with the full probe.

The archived revision and `probes/revision.json` identify the evaluation change.
The request is also recorded in the run's `pending_probe_revision.json`; the
applied probe state is authoritative after restart. OOD improvement fractions
after this change have a different denominator and include smaller repair
starts. Improving a 69-line d19 root or an 85-line d20 root does not by itself
beat the published lower bounds 72 and 90. The manifest retains both targets
and source-family provenance. The MSY2026 family overlaps construction methods
used in d17 training, so different geometry is not a claim of an unseen family.

Validation: 18 focused probe/resume tests passed on the remote CPU host.
The real 100-case manifest passed exact/deduplication preflight, and a CPU
STOP-policy coverage check attempted all 100 cases across the eight rank
partitions, including all 52 OOD attempts. This checks coverage, not model
performance; the first expanded LLM evaluation occurs on the next start.

## Full-budget evaluation and multi-node resumption

Set both probe `max_seconds` and `per_root_seconds` to null to run every case
until its search budget or sampled frontier is exhausted. This removes both
the per-case and overall evaluation deadlines; elapsed time remains a metric.
The search still honors its expansion/node limits, path turn budgets, legal
STOP actions and exhausted sampled frontiers. It does not pad finished paths.
The allocation's hard expiration remains an operational limit. For this mode,
`probe_admission_seconds` reserves time before starting a round whose probe is
due; it is an admission estimate, not a cutoff inside an evaluation.

Changing this evaluation contract requires a new pinned probe revision and
an initial baseline with unchanged weights before further optimization. Keep
the current config's newest `probe_revision` pointer when resuming. The older
OOD package's fragment describes the historical timed expansion and must not
overwrite a subsequent full-budget revision. The 26 OOD geometries, all original
cases, exact witnesses and complete search traces remain preserved.

The pipeline launches one allocation-owned worker launcher on every configured
node, with the same total world size required by the checkpoint. Each trainer
rank checks its own node's job. A node may explicitly use `launch: "extern"`
when Slurm cannot launch a step; this requires the existing SSH adoption checks
for the host and allocation device/freezer/cpuset cgroups. Visible GPU UUIDs
are passed to the inference process, while its port is derived from local rank.
Peer launch failures propagate to the owned launchers and bounded recovery.
STOP_MONITOR continues to control only hourly monitoring.

## Larger evaluation search budgets

A version2 probe revision may retain all cases, seeds and targets while changing
only search budget fields and `frontier_from_root`. It pins the full predecessor
manifest, verifies its hash, and checks its original cases against the unchanged
curriculum. Training retains its prior SearchConfig and optimizer; the revised
search configuration belongs to the evaluation manifest. Never replace it with
the historical training `search` dictionary when resuming.

The reviewed full-budget traces motivate lookahead128, children8,
overgenerate1, expansions1024 and max_nodes16384. Every call still generates
eight proposals, with all distinct fresh proposals retained. The node limit
exceeds the maximum8193 nodes possible from1024 calls with eight children.
The192-turn path budget and96-line capacity remain unchanged.

With `frontier_from_root: true`, switching focus uses the existing tree traversal
and UCB/policy prior, which visits unexpanded siblings before revisited ones.
It avoids the legacy global-frontier shortcut that breaks reward ties using
current objective. Within a focus window, the existing continuation rule remains.
The default is false, including when loading older training checkpoints.

The initial revised evaluation runs before new optimization, and all100 cases
and full traces remain retained. Full-budget evaluation has no elapsed-time
cutoff. Longer evaluation requires a larger allocation-admission reserve and
may require a longer distributed collective timeout for ranks that finish early.
These operational guards do not truncate a case's search budget. Paired-removal
actions, teacher generation, rewards and PPO collection are not changed.

## OOD success and continued search

The research success criterion is a size strictly above the pinned published
lower bound: at least 58/73/91 in dimensions 18/19/20 with the current references.
The primary metric is `probe_ood_fixed/published_lower_bound_improvement_fraction`.
Root improvement and the historical `target_size=initial_size+1` fields are
repair diagnostics. Reaching a known lower bound matches the record; it does
not improve that lower bound.

Search does not receive `target_size` as a stopping threshold. Its improvement
credit is proportional to cardinality gain, not a binary one-line reward, and
it retains the best witness while exploring until the case budget or sampled
frontier is exhausted. Neither a first repair nor a published-bound breakthrough
automatically ends a case. A sampled STOP ends that branch; it is distinct from
ending the entire search or proving optimality. Reporting changes must preserve
that distinction and the archived probe identities.

## Repeated repair curriculum

`prepare_repair_cycles.py` extends a frozen strict-jammed training set with
exactly replayed A -> B -> target paths. A and B are both genuinely jammed,
the incumbent grows at B, and another REMOVE is needed to start the second
repair. B is a training root and the final target is its original verified
training witness. Signed permutations transport the entire teacher, including
removal IDs and subsequent new rows. Generated roots are canonicalized modulo
line permutations and sign changes and excluded when they match held-out roots
or another training root. Validation/OOD witnesses never supply training labels.
Unavailable bridges are counted; original teachers remain available.

Every teacher is replayed with192 charged turns and again with exactly the
turns it needs. Training samples uniformly among that minimum, minimum+16
(capped at192), and192. All teachers also fit the256 policy-decision limit.
Sampling remains dimension -> source geometry -> root -> verified budget.
After all eight policy paths finish, separate teacher CE is eligible when no
path reaches that root's complete verified target. Initial and intermediate
jammed REMOVE decisions receive priority within the existing CE sample budget.
Synthetic teachers never acquire PPO logprobs.

The `repair_cycles_status_v2` prompt includes a truthful remaining turn/decision
budget, current and best sizes, published lower and certified upper bounds,
the next goal, jammed status, and whether the path returned to a known geometry
without progress. Reaching a published lower bound does not certify optimality.
The optional `eql` dependency provides exact graph canonicalization; ordinary
legacy environments do not import it.

Evaluation enables `repair_planning` while preserving the pinned cases, seeds,
targets and budgets. Within a focus window, exact no-progress returns lose the
old current-size tie-break advantage. A state with an add-only completion bound
above the search incumbent can continue across focus windows, and new jammed
geometries enter the continuation frontier. STOP samples remain terminal edges;
the existing per-state resample limit allows another policy attempt. There is
no forced REMOVE/ADD alternation, forced pair action, STOP penalty, or automatic
stop at a target. Repair prompts depend on path history and remaining search
calls, so these evaluation nodes do not share transpositions.

A pinned version3 revision authorizes the curriculum/prompt/runtime transition
from one exact checkpoint hash. It preserves all other training identity fields,
weights, Adam, reference, round numbering and the existing W&B run. It archives
the previous evaluation manifest. Full evaluation resumes on the existing20-round
schedule; any shorter frozen-policy diagnostics are stored separately.

Set `save_interval: 1` for per-round checkpoints. Before a long probe, the trainer
saves weights, Adam and a pending-probe marker. It clears that marker only after
evaluation returns, metrics are logged, and the post-probe checkpoint is saved.
A restart replays the pending probe before another optimizer update. Each retry
gets a separate full trace archive. Latest/previous checkpoints use atomic
replacement, and cooperative allocation shutdown saves again. Hourly monitoring
remains controlled independently by `STOP_MONITOR`.

## OOD-focused schedule and solver starts

A version4 revision pins per-cohort evaluation schedules and increased OOD
search budgets while preserving the training curriculum, learned adapter,
Adam, frozen reference and original fixed probe cases/seeds. Starting at600,
train/validation run at600/700/800/... and OOD at600/625/650/675/700/....
`scheduled_manifest` derives the exact due subset; that subset is saved in each
evaluation archive and in pending-probe identity for correct restart behavior.

The original52 OOD attempts remain cohort `ood`. New starting configurations
are cohort `ood_frontier`, with their provenance and starting cardinality stated
explicitly. `prepare_ood_frontier.py` uses exact basis-reduced extension
enumeration and maximum-clique search after bounded deletions. It independently
verifies accepted witnesses, requires full rank and no remaining extension, and
deduplicates signed permutations. This is a bounded neighborhood search, not a
global optimality certificate; its witnesses never become training labels.

Per-cohort search settings are stored in `search_by_cohort`. OOD receives more
calls and resamples; all raw proposals and full trees remain archived. Search
records best cardinality at power-of-two call counts, including1024, so reports
can show the effect of additional compute. Root sizes, policy gains and published
bound improvements are separate metrics; a solver-provided improvement already
present at the start is not counted as `policy_new_lower_bound_improvements`.
The extra frontier can rotate through a pinned four-probe cycle. Cases without
a rotation slot are always due with their cohort; slot-specific cases rotate at
600/625/650/675 and repeat from700. Original OOD cases never rotate. The master
root counts describe the eligible pool; each archived subset gives actual counts.
Search also records REMOVE/STOP behavior at new jammed geometries, separately
for states at the current incumbent, and non-progress return edges.

Each rank also saves its compact results before distributed aggregation, keeping
completed evidence if a later rank or collective fails. Monitoring compares each
case's protocol hash across schedules, so an OOD-only625 report can be compared
with the OOD cases at600. Train/validation absence at625 is intentional and does
not count as a regression or missing evaluation.
