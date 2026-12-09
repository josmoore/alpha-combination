#!/bin/bash
# Prepare the dated, available-data run on a SLURM compute node.
# The final signal date is 2025-10-15; its forward return ends 2025-10-16.
# Keep this script with the study so the data extraction can be reviewed.
#SBATCH --job-name=alpha-combination-prepare
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/josmoore/backtester-2026/alpha-combination/prepare-%j.out
#SBATCH --error=/home/josmoore/backtester-2026/alpha-combination/prepare-%j.err

set -euo pipefail
cd /home/josmoore/backtester-2026
set -a
source .env
set +a
export ALPHA_TEST_END=2025-10-15
export ALPHA_RUN_NAME=through-2025-10-16
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

.venv/bin/python alpha-combination/experiment.py check
.venv/bin/python alpha-combination/experiment.py prepare
.venv/bin/python alpha-combination/experiment.py fit
.venv/bin/python alpha-combination/experiment.py inputs
