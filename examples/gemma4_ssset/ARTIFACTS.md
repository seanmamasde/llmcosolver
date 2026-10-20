# Experiment artifacts

`artifacts/` contains the stopped experiments and is excluded from Git.
Files at least 1 MiB are hardlinked to the original files; smaller files are
independent copies. Deleting an old pathname preserves the new pathname, but
editing a hardlinked file in place changes both views. Treat this directory as
historical data and write new runs under `outputs/`.

| Path under artifacts/ | Contents |
|---|---|
| `models/` | Original base model and tokenizer |
| `checkpoints/` | Earlier run checkpoints; the per-step mainline history is on the VM (below) |
| `checkpoints_archive/` | Earlier archived checkpoints |
| `outputs/` | SFT/RL runs, evaluation results, full trees, generation traces and run configuration |
| `logs/` | Local logs and W&B run files |
| `data/` | Training-root parquet files |
| `datasets/` | Salem witnesses and geometric construction/repair datasets |
| `n121_search/` | Earlier search outputs |
| `reports/` | Experiment reports and run notes |

Python environments and regenerable JIT/cache directories are not included.
Historical run files retain their original recorded paths; the example commands
use the local artifact paths below instead of those old launcher paths.

## Mainline assets

- Frozen SFT base: `outputs/g4_base_rules_20260913/sft/merged/`.
- Latest full checkpoint (VM only): `ablation_backups/g4_h192_resume838_20260925/repair_step_001060/resume_state/`.
- Checkpoint 910 adapter: `outputs/g4_checkpoint910_redo15_3h_20260930/adapter/`. Its full resume
  state with Adam is VM only: `ablation_backups/g4_h192_resume838_20260925/repair_step_000910/resume_state/`.
- RL roots: `data/data_roots_frontier_shift_5_120.parquet`.
- Expert repairs: `outputs/g4_h192_resume838_20260925/repair_data/train.jsonl`.
- Latest evaluation: `outputs/g4_checkpoint910_redo15_3h_20260930/`.

Evaluation 910 finished 14 full targets and an accepted partial n=211 window.
Its `summary.json`, `global_best_sets.json`, and `sessions/` contain the results.

## Independent VM copy

`~/src/llmcosolver_solver/backups/gemma4_ssset/` contains an independent copy of the
base/SFT models, latest838-1060 checkpoint segment and training outputs,
evaluations200/449/910, roots, collected datasets, logs and reports. The original
local experiment directories remain available for manual review.

The per-step checkpoint history formerly under `checkpoints/ablation_backups/` (11,651
files, 534.7 GiB, including the 910 and 1060 resume states) is only on the VM, at
`/work/llmcosolver_backup/ablation_backups/`; `/work/llmcosolver_backup/ablation_backups.sha256`
lists the SHA-256 of every file. Copy a step back to `artifacts/checkpoints/ablation_backups/`
before resuming from it.
