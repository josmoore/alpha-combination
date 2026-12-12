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
cd "${SLURM_SUBMIT_DIR:-.}"
export PYTHONPATH="${SF_QUANT_SRC:-$HOME/libraries/sf-quant/src}"
export POLARS_MAX_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[ -f signal_names.env ] && source signal_names.env
python="${SF_PYTHON:-$HOME/sf-quant-comb-alphas/.venv/bin/python}"
if [[ "${1:-}" == "prep" ]]; then
    # Data preparation (once): panels and assets 2000-2026, then CRSP recovery of missing returns.
    cd data_prep
    "$python" -u prepare_history.py --first 2000 --last 2026 --output prepared
    "$python" -u recover_returns.py prepared --continue-audit
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    "$python" -u run.py "$1" "$SLURM_ARRAY_TASK_ID"
else
    "$python" -u run.py "$@"
fi
