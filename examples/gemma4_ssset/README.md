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
directory contains `train_step.json`, `optimizer.pt`, and `lora_adapter/`.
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
  --adapter artifacts/checkpoints/ablation_backups/g4_h192_resume838_20260925/repair_step_000910/resume_state/lora_adapter \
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
