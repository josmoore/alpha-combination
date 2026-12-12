"""Settings for the signal-tilt study. Read BYU_ORC_AGENTS.md before running on Fulton.

Every number that defines the experiment lives here so the code and README agree.
"""
import os
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

# Prepared 2000-2026 panels from the 18 Nov Black-Litterman run: sf-quant scores,
# dated Russell 3000 universe, cap-weight benchmark, returns with CRSP repairs.
PREP = Path(os.environ.get(
    "TILT_PREP", Path.home() / "q-bot/five-signal-split-20261118/black-litterman/prepared"))

SIGNALS = ("barra_momentum", "barra_reversal", "ivol")

# Ridge grid (half-life in trading sessions, penalty on standardized coefficients).
HALF_LIVES = (63, 126, 252, 504, 1260)
PENALTIES = (0.5, 5.0, 18.0, 50.0, 75.0, 125.0)
GRID = [(h, p) for h in HALF_LIVES for p in PENALTIES]

# Equal weighting standardizes each score with the same trailing estimator,
# using this half-life, so equal and ridge alphas share one score scale.
EQUAL_STANDARDIZATION_HALF_LIFE = 252

TE = 0.025          # predicted annual tracking-error cap
TILT = 0.01         # tilt = 1% of the sum of absolute signal weights

# Time split, by EXECUTION date. 2000-2004 labels only warm up the ridge.
TRAIN_START = date(2005, 1, 1)
TRAIN_END = date(2014, 12, 31)
TEST_START = date(2015, 1, 1)

WORKERS = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
