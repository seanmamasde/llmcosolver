# Gemma4 equiangular-line SFT and online RL

For the published strict-jammed checkpoints and a portable evaluation command,
start with [RELEASE.md](RELEASE.md). It pins the Hugging Face data/model revisions,
reconstructs the required SFT reference and runs the original fixed OOD cases.

## Exact sign repair training

`llmcosolver.equiangular_repair` builds complete, replay-verified teacher paths.
It retains a witness prefix, adds other legal lines until jammed below the target,
then removes the distractors and reconstructs the larger source witness. Candidate
order is shuffled, and every teacher suffix fits the displayed remaining budget.
Current matrix, pending signs, best witness and initial cardinality round-trip in
each action record. These are shortest-to-the-retained-prefix recipes, not claims
of globally shortest repair or optimal intermediate decisions.

```bash
python -m llmcosolver.equiangular_repair \
  --witnesses datasets/SNAPSHOT/fixed_angle_best.jsonl.gz \
  --out datasets/REPAIR_ACTIONS --train-trajectories 96 --eval-trajectories 12
```

The angle grid includes the exact algebraic `1/sqrt(5)` case. `SignEnv` supports
that field and the rational angles without floating-point rank certificates.
Training uses d2-14; d15-18 remain OOD. The environment cap is64lines. Full-source
geometry classes are disjoint across splits; shared construction lineage and
small subconfigurations may remain. Witness angles define conditional tasks;
the model does not choose an angle during an episode.

Use `llmcosolver.equiangular_repair:environment` and
`llmcosolver.equiangular_repair:Curriculum` in the run configuration. Roots and
experts sample dimension first, weight scopes capable of reaching the global
reference, then sample repair/construction trajectories. `repair_probability`
is conditional on repairs being available in that scope. Experts sample an action
from a complete training trajectory and never enter PPO.

`search.policy_prior=true` retains raw proposal counts as a smoothed branch prior
for selection and lookahead ordering. Force only ADD/REMOVE for this recipe;
forcing both PLUS/MINUS defeats sign proposal selection. `training.informative_only`
filters zero-advantage policy examples before the per-rank cap. Synthetic positive
imitation is retained. Free sign decisions still cost model expansion calls,
while completed lines/removals consume the action horizon.

Fixed probes support repeated seeds, per-root time limits, best-seen restoration,
global-reference metrics and anytime scores for incomplete searches. Keep the
RandomPolicy baseline on the same manifest and report completion rates. The
online loop can archive improved exact presentations and replay-checked paths
under `witnesses/`; these hashes do not claim switching/permutation uniqueness or
mathematical novelty. Archived paths are off-policy data and never fed into PPO.

The multi-node `run_rl.py` launcher also accepts `stage: sft` to run the existing
supervised trainer on the same allocation-owned process group. Complete fresh
SFT, merge it as the frozen reference, then initialize a fresh RL adapter and Adam.
Run `--smoke` on every node before training to verify NCCL and allocation cgroups.
All machine paths, allocation IDs, dataset manifests and W&B IDs stay in ignored
run configurations. The following sections describe the earlier full-row recipe.

This example uses a frozen snapshot of the exact EQL collectors. The first SFT
warmup learns full Seidel-row ADD, REMOVE and STOP actions from feasible witness
states. Training and evaluation angles and dimension ranges are explicit.

Generated data belongs under `datasets/` and new training runs under `outputs/`.
The original base weights and existing Salem-Spencer adapters are read-only.
SFT saves a separate EQL LoRA adapter and resumable optimizer checkpoint;
it does not write another full merged base model.

## Data preparation

```bash
python -m llmcosolver.equiangular_sft data \
  --witnesses datasets/SNAPSHOT/fixed_angle_best.jsonl.gz \
  --out datasets/ACTION_DATA
```

Defaults sample512single-action examples per training dimension2..14. Validation
uses disjoint canonical full-witness geometry classes; the higher-dimensional
probe uses dimensions15..18. Rare small scopes remain represented in training.
Equivalent full witnesses embedded in different dimensions stay in the same
split, and identical validation prompts are excluded from the training prompts.

Within each dimension the generator balances available ADD/REMOVE/STOP kinds,
then chooses an angle and witness. Permutations and independent line sign flips
are augmentation, not new geometry classes. ADD is a certified extension of a
feasible witness prefix; REMOVE uses a valid line index. STOP examples attain a
rigorous fixed-angle or global upper bound, rather than treating every search
incumbent as optimal. Each example is replayed by the exact environment.

The declared angle grid is1/2,1/sqrt(5),1/3,1/5,1/7; state matrices are capped at
48lines and environments at64lines. These caps are explicit dataset/runtime
limits, not mathematical upper bounds. Larger frozen witnesses remain available
for later curricula. No matrix or target token sequence is silently truncated.

## Training

```bash
# On the allocated compute node, with paths/resources in an ignored run config:
python run_sft.py --config outputs/RUN/config.json --bootstrap
```

The reusable trainer is `llmcosolver.supervised_sft`. It uses the existing generic
Trainer in expert-only mode: one globally action-token-normalized CE update and
no PPO/search updates. The supervised span is the action JSON plus exactly one
EOS token. LoRA parameters and Adam moments stay FP32; base weights are frozen
BF16. Training mode enables non-reentrant activation checkpointing. Distributed
initial synchronization sorts named parameters/buffers and checks their signatures
before collectives; gradient reductions likewise use a stable parameter order.

The initial recipe is a fresh rank32/alpha32 adapter on the original Gemma4 base,
learning rate1e-4, four examples per GPU per update, microbatch1, context8192 and
action cap256. With4GPUs and6656training rows, one pass gives416updates. The data
order is deterministic and examples are not recycled within that pass.

Rank0 logs online to W&B. Validation reports teacher-forced action+EOS CE, strict
JSON/schema rates, exact action legality, generated action-kind counts and legal
ADD counts. Any legal generated action is accepted; an arbitrary teacher row is
not the only valid answer. These diagnostics do not claim successful construction
of a complete optimum or readiness for RL.

Files under the run output:

- `wandb_run.json`: W&B URL and run identity.
- `metrics.jsonl`, `progress.json`, `validation/`: local metrics and generated probes.
- `latest.pt`: atomic, resumable trainable-parameter and optimizer state.
- `adapter/`: adapter/tokenizer export after completion or a saved early stop.
- `effective_config.json`: data checksums, model/protocol and actual token bounds.
- `owner_state.json`, `launcher.log`, `placements/`: allocated-process status.

Models are loaded only from local paths. W&B online authentication must already
be available; the trainer does not silently fall back to offline logging.

## Multi-node online RL

`run_rl.py` joins allocation-owned GPU steps into one torchrun process group.
Launch it once on each allocated node, with its zero-based `--node-rank` and the
same ignored config. `--smoke` first exercises cross-node NCCL reductions and
records the actual per-rank allocation cgroups. `--bootstrap` detaches the owner.

```bash
python run_rl.py --config outputs/RUN/config.json --node-rank 0 --smoke --bootstrap
# Run the matching command with --node-rank 1 on the second allocated node.
# After the smoke check passes, repeat both commands without --smoke.
```

The reusable `llmcosolver.online_rl` loop uses the generic Trainer for two
action-token PPO/search-imitation updates and one separately sampled expert CE
update. No synthetic or expert tokens receive fabricated behavior logprobs.
An EQL curriculum reconstructs the exact SFT full-geometry split from checksummed
frozen witnesses. Roots balance dimensions, then angles, then training witnesses;
signed permutations and empty/uniform/near-witness prefixes diversify states.
The expert mix gives ADD more weight than REMOVE or STOP; STOP still only comes
from SFT records attaining a rigorous upper bound. Full-row proposals are not
restricted to the environment's finite baseline menu.

Each node reconstructs the same BF16 SFT-merged reference under node-local `/tmp`.
Both nodes compare merged-weight checksums. A fresh FP32 RL adapter starts at the
SFT policy; disabling that adapter supplies the frozen SFT KL reference. Original
raw weights and the SFT adapter are immutable. The merged weights are disposable
and reproducible from the recorded raw revision and SFT adapter checksums.

Each learner has an isolated single-GPU vLLM process, outside the training process
group. Every round exports a new adapter version into one of two local slots,
checks its checksum, evicts the previous inference adapter, and clears prefix
caches. Actual temperature1/full-support sampled-token logprobs are retained.
Inference sleeps during learning. Sampled action logprobs are checked against
the learner before updates; a substantial mismatch stops the run rather than
silently replacing behavior probabilities. Global action-token normalization
and gradient SUM happen exactly once, with no DDP wrapper.

Runtime bounds are explicit in the run config, including H/L/K/E/R tree budgets,
node limits, context and generation lengths, allocation deadline, and disk reserves.
Trees report walltime termination separately from completed search budgets.
Rank0 logs real policy/imitation token counts, nonzero advantages, policy ratios,
gradient norms, legal ADD rates, training-root gains and held-out single-action
probes to W&B. These probes are not complete-construction or optimality benchmarks.

Shared output is bounded: `latest.pt` plus `previous.pt`, one exported `adapter/`,
two trace slots per rank, rolling logs, and current/initial validation samples.
Large model weights, inference logs, caches and temporary adapters are local.
`progress.json`, `latest_round.json`, `checkpoint.json`, `workers/`, `placements/`
and `owner_node*.json` expose actual progress and containment. Disk free space and
run size are logged to W&B; crossing a reserve requests a cooperative checkpoint
and stop. `STOP_RL` requests the same at the next round boundary. The earlier
allocation end governs the common run, with an explicit shutdown reserve.

To continue on a later allocation, create a new ignored output/config with
`resume` pointing to the earlier `latest.pt` and `resume_sha256` recording its
checksum. The full optimizer and round counter are restored. A checkpoint in the
new output takes precedence on subsequent restarts. Keep the original semantic
configuration, world size, and reconstructed reference path; node placement,
allocation deadline, and `max_rounds` may change. The first resumed round is
checkpointed immediately, then normal save intervals apply. Use the same W&B ID
for a continuous experiment curve. Allocation monitoring is separate from this
launcher; the launcher does not submit or discover replacement jobs.

## Fixed search probes

An optional `probe` config enables evaluation-only tree searches on a persisted
root bank. The initial recipe uses16train,16validation and16OOD roots, an interval
of10completed RL rounds, fixed selection/search seeds and the training tree
budgets. A probe also runs immediately after restoring a checkpoint, establishing
the starting score. One RL round still consists of two policy updates and one
expert update; probe searches perform no optimizer updates.

Roots come from the existing checksummed action-data geometry partitions. They
are normalized to the search horizon, deduplicated, and selected across dimension,
angle and prefix-size buckets. Validation/OOD source geometries exclude the full
training geometry partition, and their exact normalized states exclude all SFT
training states. Shared subconfigurations under other symmetries are not claimed
to be disjoint. Roots already attaining their target are excluded.

The score target is the source's exactly verified witness size. It is labelled a
proven fixed-angle optimum only when it equals a rigorous fixed-angle upper bound.
The full target witness and teacher action are never included in the model prompt.
The probe uses the same hybrid search, including mathematical synthetic fallback,
as training. `improved_paths_with_synthetic_add_fraction` makes that assistance
visible; the scores are not a standalone neural-policy benchmark.

W&B namespaces are `probe_train_fixed`, `probe_validation_fixed` and
`probe_ood_fixed`. Each uses its own `policy_completed_round` X-axis, identifying
the actual policy evaluated. Primary charts are `best_seen_ratio_mean`,
`best_seen_gap_mean`, `target_reached_fraction`, `mean_gain` and
`target_gap_closed_mean`; per-dimension ratio charts are also logged. Check
`complete_fraction` and `roots_completed_global`: walltime/context-limited roots
are explicitly marked incomplete and excluded from full-budget score averages.
Targets can be exceeded when they are lower-bound witnesses; ratios are not clipped.

Probe data never enter PPO or expert sampling. Learner mode/RNGs are preserved,
and inference is explicitly synchronized to the evaluated post-update checkpoint.
The existing training identity and Adam state are restored unchanged. A separate
optional checkpoint `evaluation_state` binds the probe manifest and schedule,
allowing explicit addition to older checkpoints while rejecting later silent
probe changes. Model stopping tokens are included in the probe manifest.

`probes/manifest.json` and `enablement.json` identify the frozen suite and its
introduction round. `probes/latest.json` summarizes the latest evaluation; two
rotating `slot*.json` files keep per-root results and verified best witnesses.
Checkpoints are saved after probes.

Set `probe.retain_traces: true` for diagnosis. Every evaluated case is retained in
`probes/traces/round_NNNNNN/<attempt>/` as compressed JSONL, with the fixed manifest,
adapter checksum and exported adapter, source snapshots, and complete results.
Repeated evaluations of the same round use separate attempt directories. These
files are never rotated; include their growth in `max_run_gib` and disk reserves.

Each trace records exact states and environment keys, parent/canonical links,
all model proposals before deduplication, candidate filtering and synthetic
fallbacks, selection scores, budgets, and changes to visits/values after every
backup. The subprocess vLLM backend also records actual chat messages and prompt
IDs, decoded prompts, raw response tokens including stop tokens, token logprobs,
finish reasons, sampling seeds, and loaded adapter identity. `tree` events contain
node deltas: merge each event's fields by node ID to reconstruct the full tree.

Capture uses memory during the timed search; JSON compression happens after each
case. The original walltime cap still applies, so tracing overhead can reduce the
number of expansions. Compare actual calls as well as scores, and use the saved
models and seeds for subsequent controlled replays. Old summary-only evaluations
cannot supply raw candidates retrospectively.

Verify a captured case by replaying every edge with the configured environment:

```bash
python -m llmcosolver.inspect_search_trace /path/to/case.jsonl.gz \
  --environment-factory llmcosolver.equiangular_repair:environment
```

This checks complete states, environment keys, actual prompt messages, adapter
identity, transpositions, final backup values, and the reported best witness.
With tracing enabled, single-action evaluations also retain each teacher target,
token likelihoods, prompt and raw greedy response under `validation/history/`.

## Search effort and training credit

`call_bounded_focus_matched_returns_v2` bounds each continuous focus window by
both `lookahead` charged environment turns and `lookahead` inference calls.
Free sign decisions therefore cannot consume the entire search in one window.
At a boundary, search switches to another unexpanded, nonterminal, non-alias
frontier, ranked by search credit, current objective, depth, then sample count.
This preserves deep partial constructions instead of repeatedly starting shallow
paths from the root. Ordinary traversal explores existing unexpanded children
before retrying their parent or preferring a previously explored child.

Search credit still backs up the best observed continuation for navigation.
Training credit is separate: each branch records its best locally observed
return against the number of inference calls spent inside its parent-pointer
subtree. Sibling advantages compare these histories at the smallest common call
count. Later gains from a more heavily searched branch cannot influence an
earlier equal-effort comparison. A nonterminal sibling with no local calls makes
the policy group unknown and ineligible for PPO. True terminal/invalid outcomes
are already known; canonical aliases do not inherit free training evidence from
another branch. Synthetic imitation uses the same matched-effort comparison.

Traces expose `local_calls`, `return_history`, `training_credit`,
`comparison_calls`, and `advantage_ready`. A small comparison budget is a short
finite-search estimate, not proof of an action's ultimate mathematical value.
If no policy examples qualify, the optimizer skips that PPO update; expert CE
still runs. Never create a dummy Adam step to preserve a nominal update count.

Checkpoints and probe result metadata include `search_semantics`. Loading an old
checkpoint under the new algorithm requires the explicit run option
`migrate_search_from: turn_focus_final_credit_v1`; the source is preserved and
the migration round is recorded while restoring adapter and Adam state exactly.
The original fixed root manifest remains immutable and results identify the new
search semantics separately. Comparisons across this boundary change the search
algorithm as well as the checkpoint, and must not be presented as learning-only
gains. Random baselines using the previous semantics are labelled accordingly.

## Independent group-rollout diagnostics

`llmcosolver.group_rollouts.collect_group` samples independent trajectories from
one exact root with equal decision caps and true behavior token logprobs. It uses
the observed best cardinality gain (minus an invalid-action penalty), without an
efficiency bonus, for group-relative returns. Different sampled outcomes provide
credit to the sampled actions along their own trajectories. Tied or incomplete
groups provide no PPO examples; synthetic actions are rejected. Reaching a
rigorous fixed-angle upper ends a trajectory immediately. The decision cap counts
free sign decisions, while the environment retains its separate charged budget.

The diagnostic curriculum samples repair/construction phase first, then a
dimension/angle key, then an unsolved intermediate state from the training split.
It preserves pending signs and the incumbent witness, and excludes states whose
best witness already meets the rigorous fixed-angle upper. It does not use
validation/OOD roots for training. This collector is an explicit alternative
training contract; the production tree-search contract is not silently replaced.

Probe results now include `anytime_target_reached_fraction` and target counts,
even when searches hit their walltime cap. The original global-optimum fraction
is preserved alongside `global_target_cases`,
`global_target_impossible_at_fixed_angle`, and
`global_target_not_ruled_out_cases`. "Not ruled out" by an upper bound is not a
proof of attainable optimum. These denominators explain scope constraints; they
do not turn unchanged solutions into model improvement.
