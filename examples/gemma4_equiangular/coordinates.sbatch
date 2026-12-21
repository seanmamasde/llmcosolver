#!/usr/bin/env bash
#SBATCH --job-name=eql-coordinate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=eql-%j.log
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the llmcosolver checkout}"
: "${GEMMA_BASE:?Set GEMMA_BASE to the local Gemma 4 26B A4B snapshot}"
: "${TUNE72:?Set TUNE72 to the coordinate/tune72 directory}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/../extremal${PYTHONPATH:+:$PYTHONPATH}"
exec python -B examples/gemma4_equiangular/coordinate_search.py \
  --mode model --base "$GEMMA_BASE" --adapter "$TUNE72" \
  --out "runs/eql-${SLURM_JOB_ID}" "$@"
