#!/bin/bash
# Rebuild optimizer inputs after the 2025 risk-model outage was identified.
# It records and omits dates with no predicted beta for any benchmark name.
#SBATCH --job-name=alpha-combination-inputs
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/josmoore/backtester-2026/alpha-combination/inputs-%j.out
#SBATCH --error=/home/josmoore/backtester-2026/alpha-combination/inputs-%j.err

set -euo pipefail
cd /home/josmoore/backtester-2026
set -a
source .env
set +a
export ALPHA_TEST_END=2025-10-15
export ALPHA_RUN_NAME=through-2025-10-16
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python alpha-combination/experiment.py inputs
