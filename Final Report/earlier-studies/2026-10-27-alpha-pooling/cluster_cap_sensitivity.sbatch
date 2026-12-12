#!/bin/bash
# Revalue the completed daily portfolios with a 50% single-stock return cap.
#SBATCH --job-name=alpha-combination-cap-check
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/josmoore/backtester-2026/alpha-combination/cap-%j.out
#SBATCH --error=/home/josmoore/backtester-2026/alpha-combination/cap-%j.err

set -euo pipefail
cd /home/josmoore/backtester-2026
set -a
source .env
set +a
export ALPHA_TEST_END=2025-10-15
export ALPHA_RUN_NAME=through-2025-10-16
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python alpha-combination/cap_sensitivity.py
