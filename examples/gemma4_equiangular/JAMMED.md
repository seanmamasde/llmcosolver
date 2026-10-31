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
