#!/bin/bash
# Follow BYU_ORC_AGENTS.md. Usage: sbatch [--array=YEARS] run.sbatch STAGE
#SBATCH --job-name=adaptive-comb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd /home/josmoore/q-bot/adaptive-combination-20261130
export PYTHONPATH=/home/josmoore/libraries/sf-quant/src
export POLARS_MAX_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/home/josmoore/sf-quant-comb-alphas/.venv/bin/python
stage="$1"
if [[ "$stage" == strategy ]]; then
    "$python" -u run.py "$stage" "$SLURM_ARRAY_TASK_ID"
else
    "$python" -u run.py "$stage"
fi
