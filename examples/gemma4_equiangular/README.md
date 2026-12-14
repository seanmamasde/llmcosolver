# Equiangular-line sign construction and repair

The `extremal` sign environment checks `G = I + alpha*S` exactly. The policy
builds a new row sign by sign, then commits it, removes a line, or stops. The
angle, ambient dimension, capacity and charged horizon are part of the task.
An improvement within a fixed-angle search is not a free-angle optimum.

For fresh training, the six evaluation revisions and the round-800 checks, see [the geometry guide](../../docs/geometry.md). For downloads, the CPU consistency check, SFT merge and GPU evaluation, follow the [inference guide](../../docs/inference.md#equiangular-lines). The [release manifest](release.json) pins both Hub revisions, including the separate evaluation bank.

The Hub dataset supplies `gemma4_equiangular/sft/` (actions and their
trajectories) and `gemma4_equiangular/repair_cycles/` (multi-stage teacher
trajectories). Both have train and validation splits. Use
`llmcosolver.equiangular_jammed:environment` and `evaluation_splits: ["validation"]`
for the SFT data. Keep the two partitions and source geometry IDs intact.
Use `python -m llmcosolver.supervised_sft --help` for the config entry point.

`run_sft.py`, `run_rl.py` and `run_jammed.py` are launchers for an existing
allocation. The [review dataset](https://huggingface.co/datasets/rl-bandit-lab/extremal/tree/publication-review-20261213/gemma4_equiangular/probes) includes the probe bank for the historical RL evaluator. You can also [verify the saved results on CPU](../../docs/inference.md#equiangular-certificates).
Install the GPU stack from `requirements-gpu.txt` in a new environment on a
CUDA 13-compatible host. The updated stack is not a bitwise replay of the
historical CUDA 12.9 experiment.
