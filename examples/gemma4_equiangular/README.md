# Gemma4 equiangular-line SFT and online RL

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
No unbounded probe tree history is retained. Checkpoints are saved after probes.
