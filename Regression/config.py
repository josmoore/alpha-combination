"""Settings for the 1 Dec 2026 research round (regressions + AMRW eta grid + signal sets).

All research choices confirmed with the user on 1 Dec 2026:
  * excess return  y = r_i - beta_i(previous day) * r_benchmark   (benchmark = cap-weighted R3000)
  * pooled panel regressions with intercept, raw coefficients used as-is (negatives allowed)
  * windows: rolling 5y, exponential decay with 3y half-life, expanding from 2000
  * OLS and ridge (shrink to 0, one penalty per frequency, chosen on 2000-2004 data only)
  * daily and monthly rebalancing; regression/portfolios start 2005; TE target 2.5%
  * AMRW Version 1 only, 4 etas, 3 signal sets, from equal alphas at the first 2000 date
"""
import math
import os
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ALPHA_DIR = OUT / "alphas"
OBS_DIR = OUT / "obs"
PREP = Path(os.environ.get(
    "ADAPT_PREP", Path.home() / "q-bot/five-signal-split-20261118/black-litterman/prepared"))

# Standard momentum / reversal sf-quant names: confirmed by probe.py (see results/probe.txt).
STD_MOM = os.environ.get("STD_MOM", "momentum")
STD_REV = os.environ.get("STD_REV", "reversal")
CORE = ("barra_momentum", "barra_reversal", "ivol")
SIGNALS = CORE + (STD_MOM, STD_REV)              # everything loaded; strategies pick subsets
ALPHA_COLS = tuple(f"alpha_{s}" for s in SIGNALS)
SETS = {"core3": CORE, "plus_mom": CORE + (STD_MOM,), "plus_mom_rev": CORE + (STD_MOM, STD_REV)}

TE = 0.025
DATA_START = date(2000, 1, 1)
PORT_START_REG = date(2005, 1, 1)
END = date(2025, 7, 3)                           # last reliable date from the 30 Nov data audit
LAMBDA_FIT_END = date(2004, 12, 31)              # ridge penalty chosen from labels known by then
SHRINK_TARGET = 0.5                              # ridge: standardized coefficient norm = 50% of OLS

# Regression windows, in periods (sessions for daily, months for monthly).
WINDOWS = {"daily": {"roll5y": 1260, "decay3y": 756, "expanding": None},
           "monthly": {"roll5y": 60, "decay3y": 36, "expanding": None}}
MIN_OBS = 1000                                   # stock-periods needed before a fit is used

# AMRW Version 1
PERTURB_DIVISOR = 300.0
PRIOR = 1.0
ETAS = (30.0, 100.0, 300.0, 1000.0)
SPLITS = [(date(2010, 1, 1), "train 2000-2009 / test 2010-2025"),
          (date(2015, 1, 1), "train 2000-2014 / test 2015-2025"),
          (date(2020, 1, 1), "train 2000-2019 / test 2020-2025")]

# Strategy list (index = Slurm array task id).
STRATEGIES = []
for freq in ("daily", "monthly"):
    for method in ("ols", "ridge"):
        for window in ("roll5y", "decay3y", "expanding"):
            STRATEGIES.append(dict(name=f"reg_{freq}_{method}_{window}", kind="reg", freq=freq, method=method,
                                   window=window, set="core3", start=PORT_START_REG))
for freq in ("daily", "monthly"):
    for s in SETS:
        STRATEGIES.append(dict(name=f"eq_{s}_{freq}", kind="eq", freq=freq, set=s, start=DATA_START))
for freq in ("daily", "monthly"):
    for s in SETS:
        for e in ETAS:
            STRATEGIES.append(dict(name=f"amrw_{s}_{freq}_eta{e:g}", kind="amrw", freq=freq, set=s, eta=e,
                                   start=DATA_START))

# Added 2 Dec 2026 (user request): weekly = every 5 sessions, semimonthly = twice a month
# (mid-month = last session on or before the 15th, and month-end). Core 3 signals only.
for freq in ("weekly", "semimonthly"):
    STRATEGIES.append(dict(name=f"eq_core3_{freq}", kind="eq", freq=freq, set="core3", start=DATA_START))
    for e in ETAS:
        STRATEGIES.append(dict(name=f"amrw_core3_{freq}_eta{e:g}", kind="amrw", freq=freq, set="core3", eta=e,
                               start=DATA_START))
FREQS = ("daily", "weekly", "semimonthly", "monthly")

WORKERS = min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
