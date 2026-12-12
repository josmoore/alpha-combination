#!/bin/bash
# Fit the dated ridge history and make annual optimizer inputs.
# This stage can run after preparation even if the risk-model coverage audit
# reports a gap; the regression uses observed alphas and forward returns.
#SBATCH --job-name=alpha-combination-fit
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/josmoore/backtester-2026/alpha-combination/fit-%j.out
#SBATCH --error=/home/josmoore/backtester-2026/alpha-combination/fit-%j.err

set -euo pipefail
cd /home/josmoore/backtester-2026
set -a
source .env
set +a
export ALPHA_TEST_END=2025-10-15
export ALPHA_RUN_NAME=through-2025-10-16
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python alpha-combination/experiment.py fit
.venv/bin/python alpha-combination/experiment.py inputs
