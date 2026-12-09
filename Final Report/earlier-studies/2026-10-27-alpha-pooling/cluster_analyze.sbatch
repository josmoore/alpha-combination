#!/bin/bash
# Validate every completed optimizer file, simulate the two trade schedules,
# and create the result tables, figures, and PDF on a compute node.
# Run only after all 140 annual weight files exist.
#SBATCH --job-name=alpha-combination-analyze
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/home/josmoore/backtester-2026/alpha-combination/analyze-%j.out
#SBATCH --error=/home/josmoore/backtester-2026/alpha-combination/analyze-%j.err

set -euo pipefail
cd /home/josmoore/backtester-2026
set -a
source .env
set +a
export ALPHA_TEST_END=2025-10-15
export ALPHA_RUN_NAME=through-2025-10-16
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python alpha-combination/experiment.py analyze
