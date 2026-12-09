"""Settings for the adaptive marginal-performance signal-combination experiment.

Read BYU_ORC_AGENTS.md before running on Fulton. All experiment constants live here.
"""
import math
import os
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ALPHA_DIR = OUT / "alphas"

# Prepared panels from the 18 Nov Black-Litterman run: dated Russell 3000 universe,
# cap-weight benchmark, predicted beta, specific risk, returns, CRSP repairs.
PREP = Path(os.environ.get(
    "ADAPT_PREP", Path.home() / "q-bot/five-signal-split-20261118/black-litterman/prepared"))

SIGNALS = ("barra_momentum", "barra_reversal", "ivol")
ALPHA_COLS = tuple(f"alpha_{s}" for s in SIGNALS)

TE = 0.025                     # annual predicted tracking-error cap (changed from 5% at user request, 30 Nov)
PERTURB_DIVISOR = 300.0        # delta = sum|c| / 300
PRIOR = 1.0

ETAS = (1.0, 10.0, 100.0)
HALF_LIVES = (21, 63, 126, 252)

# Strategy list: index = Slurm array task id.
STRATEGIES = [dict(name="constant", version="constant", eta=0.0, half_life=None)]
STRATEGIES += [dict(name=f"v1_eta{e:g}", version="v1", eta=e, half_life=math.inf) for e in ETAS]
STRATEGIES += [dict(name=f"v2_eta{e:g}_H{h}", version="v2", eta=e, half_life=h) for e in ETAS for h in HALF_LIVES]

FIRST_EXECUTION = date(2005, 1, 1)       # first portfolio = first trading date in 2005
SELECTION_END = date(2015, 6, 30)        # selection period: first 2005 date .. 2015-06-30
TEST_START = date(2015, 7, 1)

LARGE_GRADIENT_MULTIPLE = 20.0           # log |g| > 20x the running median |g| (after 50 scores)
WORKERS = min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
