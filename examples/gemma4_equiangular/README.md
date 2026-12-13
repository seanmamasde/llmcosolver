# Equiangular-line sign construction and repair

The `extremal` sign environment checks `G = I + alpha*S` exactly. The policy
builds a new row sign by sign, then commits it, removes a line, or stops. The
angle, ambient dimension, capacity and charged horizon are part of the task.
An improvement within a fixed-angle search is not a free-angle optimum.

For downloads, the CPU consistency check, SFT merge and GPU evaluation, follow the [inference guide](../../docs/inference.md#equiangular-lines). The [release manifest](release.json) pins both Hub revisions, including the separate evaluation bank.

The Hub dataset supplies `gemma4_equiangular/sft/` (actions and their
trajectories) and `gemma4_equiangular/repair_cycles/` (multi-stage teacher
trajectories). Both have train and validation splits. Use
`llmcosolver.equiangular_jammed:environment` and `evaluation_splits: ["validation"]`
for the SFT data. Keep the two partitions and source geometry IDs intact.
Use `python -m llmcosolver.supervised_sft --help` for the config entry point.

`run_sft.py`, `run_rl.py` and `run_jammed.py` are launchers for an existing
allocation. The historical RL evaluator requires a separately provisioned probe
bank; the training archive is not a complete probe or checkpoint snapshot.
Install the GPU stack from `requirements-gpu.txt` in a new environment on a
CUDA 13-compatible host. The updated stack is not a bitwise replay of the
historical CUDA 12.9 experiment.
