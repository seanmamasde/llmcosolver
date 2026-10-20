# Gemma4 Salem-Spencer example

The installed `extremal` package owns the domain, and `llmcosolver.ssset` owns
SFT, RL and evaluation. This folder contains the experiment commands and artifacts.

## Published adapters

[seanmamasde/gemma4_ssset](https://huggingface.co/seanmamasde/gemma4_ssset)
contains `sft/` and `rl/checkpoint-200`, `rl/checkpoint-449`, `rl/checkpoint-910`.
Only adapters and tokenizer files are published; full local checkpoints remain
available for optimizer resume.

The exact raw base is `google/gemma-4-26B-A4B` at revision
`24548b62aa021d562695c04aaf7758a1ea47990b`. Apply and merge the SFT adapter first,
then load the selected RL adapter. Preserve the SFT adapter's BF16 dtype during
merge (`autocast_adapter_dtype=False`); RL adapter tensors are FP32. See the model
card for the full loading example and numerical-backend considerations.

```bash
git clone git@hf.co:seanmamasde/gemma4_ssset
```

## Training datasets

The [HF dataset repository](https://huggingface.co/datasets/seanmamasde/extremal)
also publishes rule-SFT examples, frontier RL roots, expert repair trajectories,
and their exclusion reference as Parquet. See [DATASETS.md](DATASETS.md) for
configuration names, schemas, historical counts and download/training commands.

Regenerate all offline files on CPU from the public witness and exclusion tables:

```bash
python -m pip install -e ../../../extremal -e ../.. -e '.[data]'
git clone git@hf.co:datasets/seanmamasde/extremal data/hf
python generate_data.py --witnesses data/hf/salem_spencer.parquet \
  --exclusions data/hf/gemma4_ssset/repair_exclusions.parquet \
  --out data/generated --workers 4
```

`python -m gemma4_ssset data` is the equivalent installed entry point.

## Setup

Use Python 3.12 in a GPU environment matching `requirements-gpu.txt`, including
the CUDA 12.9 builds of Torch and vLLM. From this directory:

```bash
pip install -e ../../../extremal -e ../.. -e .
python -m gemma4_ssset --help
```

Run distributed commands inside an allocated compute job. See [ARTIFACTS.md](ARTIFACTS.md)
for model, checkpoint, dataset and result paths.

## Rule SFT

```bash
python -m gemma4_ssset rules --out data/rules --workers 1
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset sft \
  --model artifacts/models/gemma-4-26B-A4B --data data/rules --out outputs/sft
```

The rule gate checks held-out JSON validity, legality and ADD/REMOVE/DONE coverage.
Successful SFT writes `outputs/sft/merged`, the frozen base and KL reference for RL.

## RL

```bash
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset rl \
  --model artifacts/outputs/g4_base_rules_20260913/sft/merged \
  --roots data/hf/gemma4_ssset/roots/train.parquet \
  --repair data/hf/gemma4_ssset/repairs/train.parquet \
  --resume-from artifacts/checkpoints/ablation_backups/g4_h192_resume838_20260925/repair_step_001060/resume_state \
  --output outputs/rl-next
```

Use `--fresh` instead of `--resume-from` to initialize new RL adapters. A resume
directory contains `train_step.json`, `optimizer.pt`, and `lora_adapter/`. The 1060
resume state is kept only on the VM (see `ARTIFACTS.md`); copy it back to that path first.
`--config-only` prints settings without loading a model. `--steps` is the total
target step. Keep roots and the horizon-192 repair bank fixed when continuing a run.

The preset is H192/L80/K8/E960/R2, global roots32, microbatch4, LR3e-6,
two RL updates plus one separate expert IL update, and FP32 adapters/Adam.
Probes are pre-update: logged round s evaluates policy s-1. Difficulty EMA is
reinitialized on resume. Create `outputs/rl-next/STOP_TRAINING` to stop after a round.

## Fixed-checkpoint evaluation

```bash
torchrun --standalone --nproc_per_node=8 -m gemma4_ssset eval \
  --model artifacts/outputs/g4_base_rules_20260913/sft/merged \
  --adapter artifacts/outputs/g4_checkpoint910_redo15_3h_20260930/adapter \
  --checkpoint 910 \
  --seeds artifacts/outputs/g4_checkpoint910_redo15_3h_20260930/initial_seed.json \
  --targets 145 146 174 175 194 195 196 197 198 199 204 205 209 210 211 \
  --bridges artifacts/outputs/g4_checkpoint910_redo15_3h_20260930/bridge_baselines \
  --seconds-per-n 10800 --output outputs/eval-next --session run1
```

Evaluation uses full REMOVE menus, ADD cap32, four trees per shard per batch,
and temperature1/full-support sampling. Pass `--deadline UNIX_SECONDS
--accept-partial-tail` for a clipped final window; 300 seconds are reserved for shutdown.
Full results go to `shared/`, partial results to `partial/`, and `summary.json`
distinguishes them. Compressed trees and generation traces are under `sessions/`.
The default free-space floor is 20 GiB. `STOP_EVAL` stops at a target boundary.
Resume with the same output and a new session name.

Add `--wandb` for logging; select `--project` and `--run-name` for RL/eval,
or `--wandb-project` and `--run-name` for SFT.

## Watch a refinement run

```bash
python watch_progress.py --output outputs/YOUR_RUN --watch 30
# Equivalent installed command:
python -m gemma4_ssset progress --output outputs/YOUR_RUN --watch 30
```

The display identifies PREFIX versus TARGET and shows the actual paired schedule,
elapsed/remaining window time, ready shards, search-tree counts, and deduplicated
best sets compared with the immutable pre-refinement baseline. Equal-size counts
show the added sets; a larger cardinality is labelled `BEST`, even if fewer sets
have been found at that new size. Tree runs are not distinct witness sets or
structurally deduplicated trees. Set-element order is ignored; translations and
reflections remain distinct integer sets, matching the evaluation archive.

The display includes valid starting states and tree nodes. HF
updates occur at stage boundaries. `--no-live` uses only completed batch progress;
`--json` exposes the same data as JSON. This is a read-only terminal viewer; Ctrl-C
stops only the viewer.

## Once-per-pass root coverage

`run_coverage.py --config CONFIG --prepare` creates a new archive and the first
target's augmented root pool from a completed refinement run. Then run
`run_coverage.py --config CONFIG --bootstrap` on the configured allocated compute
node. The supervisor survives terminal disconnects and starts a normal Slurm GPU
step. Its configuration uses `workflow: root_coverage`, `targets`, the existing
checkpoint/model paths, allocation deadline, and a `source_run`. `shards` selects
the allocated GPU/worker count (default8); `cpus` defaults to four per worker.

All allocated GPUs draw from one transactional SQLite queue. An exact starting set is
assigned once per pass, independent of GPU or sampling seed. Once every root in a
pass has finished (or has been explicitly marked interrupted), a fresh pass uses
new sampling seeds. A crash does not silently reissue an already claimed root in
the same pass; interrupted coverage is reported separately.

With two targets, the default first target stops on the first exactly verified optimal witness, including
a possible seed-augmentation hit. Other shards stop cooperatively between model
requests. Its results are merged and propagated to the same optimal-cardinality
plateau before preparing the second target's roots. The engines stay loaded across
the handoff. The second target runs until the allocation's search cutoff and keeps
collecting after finding an optimum. If the first target never succeeds, it can
consume the allocation without reaching the second target.

### Timed predecessor chain

Use `workflow: timed_coverage`, consecutive `targets`, and `stage_seconds` to
assign a fixed window to each predecessor and the remaining time to the final
target. For example, `targets: [202, 203, 204]` with
`stage_seconds: [18000, 18000, null]` starts from the best sets at201, searches202
and203 for five hours each, and spends the allocation tail on204.

Prepare/bootstrap with the same entry point. All engines warm up once before the
first window opens and stay loaded across stages. Reaching an optimum does not
shorten a window. The owner waits for every shard to finish the current window,
merges its verified results with the archive, and only then builds the next root
pool from the updated predecessor best sets. Seed preparation is outside the next
fixed search window. Persistent `windows/n_N.json` files record the actual starts
and ends; restarting a session does not restart an existing clock. The final
window ends at `deadline - shutdown_margin`.

The watcher recognizes `ssset-timed-coverage-v1` and displays the complete timed
plan, active-window elapsed/remaining time, each stage's budget and state, source
predecessors, pass coverage and distinct best-set gains. Fixed stages are marked
DONE at their window boundary rather than SOLVED on the first optimal witness.

With tight shared quota, `compact_artifacts: true` preserves every completed
batch's verified best sets, task/root/seed, metrics, interruption flag and tree
summary. Full tree nodes use one atomic live snapshot per worker, reused across
batches and stages; generation-level traces are not accumulated. The artifact
policy is recorded in state/results and checked on resume. The default continues
to retain full historical trees/traces. Both modes execute identical searches and
retain the same verified solution archive and queue history.

### Jump stages from published records

Beyond n=211 no optimum is known. To test only the n where the record size rises,
build targets and starting sets from Wroblewski's
[nonaveraging-set records](http://www.math.uni.wroc.pl/~jwr/non-ave/) (plain http;
the https certificate chain does not verify):

```bash
python -m llmcosolver.ssset.eval.jump_seeds --site SITE_DIR --sizes 44 60 --out jump_seeds.json
```

`SITE_DIR` holds the downloaded `DATABASE.TXT` and `BEST.TXT`. Each record size k
gets the smallest exactly checked span of a k-set: a submitted witness, the site's
Theorem N construction from a submitted modular solution, or an endpoint deletion of
a larger witness. BEST.TXT lists a(59)=331, but deleting 331 from its a(60)<=331
witness gives a(59)<=324. The jump n receives target k and only the site's
(k-1)-element sets as starting points, never deletions of the record itself.

Set `seed_file` to that JSON and list the jump n values in `targets`; they need not be
consecutive. Each stage's roots are the augmented external seeds, independent of the
previous stage's results. The archive starts each new n from those seeds. A target
reached by greedy completion alone is recorded as `seed_augmentation` (n=272: the
submitted 52-set extends to the 53-record), so exclude such n from model evaluation.

### Continue a queue

Use a fresh output directory with `source_run`, `continue_from_queue: true`,
one target and `stop_after_first_hit: false`. Completed roots keep their IDs.
Interrupted work restarts from its root with a new seed.

Give concurrent runs independent `cache_root` directories. Previously compiled
per-shard caches can be copied to the new directories before launch. Use a distinct
`hf_path_in_repo`, such as `eval_results/continuations/RUN_NAME`, when another run
is still publishing the canonical archive. The continuation's source snapshot,
completed roots, retry history and existing optimal sets remain auditable.

Use the same `watch_progress.py --output RUN --watch 30` command for this workflow.
It automatically shows the current target, pass number, total distinct roots,
assigned/completed/in-flight/interrupted/unassigned roots, cumulative attempts,
and deduplicated best sets versus the previous completed run. The supervisor
periodically merges and publishes valid results to the configured HF model repo.
