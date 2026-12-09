#!/bin/bash
# Usage: sbatch [--array=...] run.sbatch STAGE   (array task id is passed as the stage argument)
#SBATCH --job-name=research
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
cd /home/josmoore/q-bot/research-20261201
export PYTHONPATH=/home/josmoore/libraries/sf-quant/src
export POLARS_MAX_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f signal_names.env ] && source signal_names.env
python=/home/josmoore/sf-quant-comb-alphas/.venv/bin/python
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    "$python" -u run.py "$1" "$SLURM_ARRAY_TASK_ID"
else
    "$python" -u run.py "$@"
fi
