"""Settings for the 1 Dec 2026 research round (regressions + AMRW eta grid + signal sets).

All research choices confirmed with the user on 1 Dec 2026:
  * excess return  y = r_i - beta_i(previous day) * r_benchmark   (benchmark = cap-weighted R3000)
  * pooled panel regressions with intercept, raw coefficients used as-is (negatives allowed)
  * windows: rolling 5y, exponential decay with 3y half-life, expanding from 2000
  * OLS and ridge (shrink to 0, one penalty per frequency, chosen on 2000-2004 data only)
  * daily and monthly rebalancing; regression/portfolios start 2005; TE target 2.5%
  * AMRW Version 1 only, 4 etas, 3 signal sets, from equal alphas at the first 2000 date
"""
import json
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
# Junk signals (added 2 Dec 2026, user request; details confirmed with the user):
#   day 1 (or a stock's first day): value ~ U(0,1), standardized with U(0,1)'s own mean/sd so newcomers are neutral;
#   each later day: value += U(0, x); then the stored value is re-z-scored cross-sectionally every day.
#   alpha = 0.05 (IC) x Barra specific risk x z, the production recipe. One seed; all three x share the same draws.
JUNK_X = (0.1, 0.5)      # 0.02 dropped 2 Dec (near-static); junk files built with it keep an unused column
JUNK = tuple(f"junk_x{round(x * 100):03d}" for x in JUNK_X)          # junk_x010, junk_x050
JUNK_SEED = 20261202
JUNK_IC = 0.05
JUNK_DIR = OUT / "junk"
BAB_DIR = OUT / "bab"                                 # 7 Dec 2026: betting-against-beta alpha (bab.py)
SIG_DIR = OUT / "sig"                                 # 7 Dec 2026 (late): extra signals built by sigbuild.py
EXTRA_SIGS = ("bma_rev", "path_area", "delev", "qmj", "illiq")
ALPHA_COLS = tuple(f"alpha_{s}" for s in SIGNALS + JUNK + ("bab",) + EXTRA_SIGS)
SETS = {"core3": CORE, "plus_mom": CORE + (STD_MOM,), "plus_mom_rev": CORE + (STD_MOM, STD_REV),
        **{f"core3_{j}": CORE + (j,) for j in JUNK}}
SETS["plus_mom_junk_x050"] = CORE + (STD_MOM, "junk_x050")      # 7 Dec 2026
SETS["core3_bab"] = CORE + ("bab",)                               # 7 Dec 2026
BASE_SETS = ("core3", "plus_mom", "plus_mom_rev")          # the original sets; keeps task ids 0-51 unchanged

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
    for s in BASE_SETS:
        STRATEGIES.append(dict(name=f"eq_{s}_{freq}", kind="eq", freq=freq, set=s, start=DATA_START))
for freq in ("daily", "monthly"):
    for s in BASE_SETS:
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

# Added 2 Dec 2026: core 3 + one junk signal, Equal-Alpha and AMRW (eta 300), daily and monthly, 2000-2025.
# Tasks 52-59.
for j in JUNK:
    for freq in ("daily", "monthly"):
        STRATEGIES.append(dict(name=f"eq_core3_{j}_{freq}", kind="eq", freq=freq, set=f"core3_{j}", start=DATA_START))
        STRATEGIES.append(dict(name=f"amrw_core3_{j}_{freq}_eta300", kind="amrw", freq=freq, set=f"core3_{j}",
                               eta=300.0, start=DATA_START))

WORKERS = min(32, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))   # 9 Dec: cap 8 -> 32 (te5 runs use up to 20 cpus)

# Added 2 Dec 2026: signed AMRW (no max(0, .) floor; always central differences), eta 300, from c = 1 in 2000.
# Core 3 and core 3 + junk x=0.5, daily and monthly. Tasks 60-63.
for s_ in ("core3", "core3_junk_x050"):
    for freq in ("daily", "monthly"):
        STRATEGIES.append(dict(name=f"amrwneg_{s_}_{freq}_eta300", kind="amrw", floor=False, freq=freq, set=s_,
                               eta=300.0, start=DATA_START))

# Added 7 Dec 2026 (user request; parameters chosen by Claude, user asked for reasonable choices). Tasks 64-83.
# Ridge input: expanding-window ridge fit of the same signal set and frequency (regjunk.py, labels known by the decision
# date), standardized coefficients bz -> s_j = bz_j / mean|bz| (scale-free).
#  * "ridgepull" (V2-style pull toward 0, strength set by ridge): c <- max(0, c + eta*g - kappa_j*c),
#    kappa_j = min(KAPPA_MAX, kappa0 * exp(-RP_K * s_j)); kappa0 from a half-life of 63 sessions (daily) or 3 months
#    (monthly). Strong positive ridge evidence -> weak pull; ~0 or negative -> pulled to 0 faster. Start c = 1.
#  * "hybrid": start c = 0; per-signal eta_j = eta * |s_j| (absolute value per the user); floor at 0; no pull.
#  Both: eta 300, tilt size max(sum|c|, K)/300 so it never collapses near c = 0.
RIDGE_SETS = ("core3", "core3_junk_x050", "plus_mom", "plus_mom_junk_x050")
RP_K = 1.0
RP_HALF_LIFE = {"daily": 63, "monthly": 3}
KAPPA_MAX = 0.5
for freq in ("daily", "monthly"):
    STRATEGIES.append(dict(name=f"eq_plus_mom_junk_x050_{freq}", kind="eq", freq=freq, set="plus_mom_junk_x050",
                           start=DATA_START))
    STRATEGIES.append(dict(name=f"amrw_plus_mom_junk_x050_{freq}_eta300", kind="amrw", freq=freq,
                           set="plus_mom_junk_x050", eta=300.0, start=DATA_START))
for s_ in RIDGE_SETS:
    for freq in ("daily", "monthly"):
        STRATEGIES.append(dict(name=f"amrwrp_{s_}_{freq}", kind="amrw", variant="ridgepull", freq=freq, set=s_,
                               eta=300.0, start=DATA_START, min_tilt=True))
        STRATEGIES.append(dict(name=f"amrwhy_{s_}_{freq}", kind="amrw", variant="hybrid", freq=freq, set=s_,
                               eta=300.0, start=DATA_START, min_tilt=True, c0=0.0))

# Added 7 Dec 2026 (evening). Tasks 84-101.
#  * "hybrid" re-run with renorm=True: after every update c is rescaled so sum|c| = K (direction unchanged, so the
#    portfolio is unchanged; it keeps the learning speed constant). Fixes the day-3 blow-up/freeze of the first hybrid.
#  * "ridgecap": floored AMRW V1 (start c = 1, eta 300); at every rebalance the weight shares w = c / sum(c) are capped at
#    cap_j = min(1, CAP_MULT * |bz_j| / sum|bz|) from the expanding ridge fit (CAP_MULT = 2, user's choice: with
#    CAP_MULT = 1 the caps sum to 1 and force w = ridge shares exactly, leaving AMRW no role) (labels known by that date), with water-filling: excess
#    above a cap is handed to the uncapped signals in proportion to their weights (to the room under their caps if
#    none has weight), so the shares still sum to 1. The capped c is the state carried forward.
#  * BAB marginal tilt vs Equal-Alpha (daily): fixed weights core 3 = 1 and BAB = 0.01 (an AMRW-sized tilt), and BAB = 1.
CAP_MULT = 2.0
for s_ in RIDGE_SETS:
    for freq in ("daily", "monthly"):
        STRATEGIES.append(dict(name=f"amrwhy2_{s_}_{freq}", kind="amrw", variant="hybrid", renorm=True, freq=freq,
                               set=s_, eta=300.0, start=DATA_START, min_tilt=True, c0=0.0))
for s_ in RIDGE_SETS:
    for freq in ("daily", "monthly"):
        STRATEGIES.append(dict(name=f"amrwcap_{s_}_{freq}", kind="amrw", variant="ridgecap", freq=freq, set=s_,
                               eta=300.0, start=DATA_START, min_tilt=True))
STRATEGIES.append(dict(name="fixed_core3_bab001_daily", kind="fixed", c=(1.0, 1.0, 1.0, 0.01), freq="daily",
                       set="core3_bab", start=DATA_START))
STRATEGIES.append(dict(name="fixed_core3_bab1_daily", kind="fixed", c=(1.0, 1.0, 1.0, 1.0), freq="daily",
                       set="core3_bab", start=DATA_START))

# Added 7 Dec 2026 (late): all-signals study. Candidate signals (user-confirmed list), screened one at a time as
# long-short (no long-only constraint), zero beta, 1% TE, daily, 2000-2019 only (tasks 102-112). Survivors (IR > 0
# over 2000-2019, written to results/survivors.json by the `select` stage) form the set "allsig" for the
# combination runs (tasks 113-124: Equal-Alpha, floored AMRW, signed AMRW, ridge-pull, fixed hybrid, ridge-cap;
# daily and monthly; 2000-Jul 2025, long-only, 2.5% TE).
ALL_SIGS = (STD_REV, "barra_reversal", STD_MOM, "barra_momentum", "bab", "ivol", "path_area", "bma_rev", "delev",
            "qmj", "illiq")
SCREEN_END = date(2019, 12, 31)
SCREEN_TE = 0.01
for s_ in ALL_SIGS:
    SETS[f"only_{s_}"] = (s_,)
_surv = OUT / "survivors.json"
SETS["allsig"] = tuple(json.loads(_surv.read_text())["survivors"]) if _surv.exists() else ALL_SIGS
for s_ in ALL_SIGS:
    STRATEGIES.append(dict(name=f"ls_{s_}_daily", kind="eq", freq="daily", set=f"only_{s_}", start=DATA_START,
                           end=SCREEN_END, te=SCREEN_TE, long_only=False))
for freq in ("daily", "monthly"):
    STRATEGIES += [
        dict(name=f"eq_allsig_{freq}", kind="eq", freq=freq, set="allsig", start=DATA_START),
        dict(name=f"amrw_allsig_{freq}_eta300", kind="amrw", freq=freq, set="allsig", eta=300.0, start=DATA_START),
        dict(name=f"amrwneg_allsig_{freq}_eta300", kind="amrw", floor=False, freq=freq, set="allsig", eta=300.0,
             start=DATA_START),
        dict(name=f"amrwrp_allsig_{freq}", kind="amrw", variant="ridgepull", freq=freq, set="allsig", eta=300.0,
             start=DATA_START, min_tilt=True),
        dict(name=f"amrwhy2_allsig_{freq}", kind="amrw", variant="hybrid", renorm=True, freq=freq, set="allsig",
             eta=300.0, start=DATA_START, min_tilt=True, c0=0.0),
        dict(name=f"amrwcap_allsig_{freq}", kind="amrw", variant="ridgecap", freq=freq, set="allsig", eta=300.0,
             start=DATA_START, min_tilt=True)]

# Added 9 Dec 2026: three proposed fixes (tasks 125-142), on core3, core3 + junk 0.5 and allsig, daily and monthly.
#  * "mir"  marginal-IR weighting: each signal's weight = max(0, t - MIR_Z0), t = EWMA t-stat of its realized
#           marginal-tilt score (half-life MIR_HL). Junk (t ~ 0) gets ~0; weights track evidence, not a gradient.
#  * "mve"  shrunk mean-variance on the tilt-return history: w = max(0, S^-1 mu) over the last MVE_WIN scores,
#           S shrunk halfway to its diagonal. Accounts for overlap (multicollinearity) between signals' tilts.
#  * "anchor" AMRW V1 with a pull toward the ridge-implied mix: c <- max(0, c + eta g - kappa (c - a)),
#           a = K x positive ridge shares, kappa from a 63-session (daily) / 3-month (monthly) half-life.
#  All: weights rescaled to sum to K each update (scale-free; constant learning speed); equal weights until
#  EVID_WARM scores exist (mir/mve).
MIR_HL = {"daily": 252, "monthly": 24}
MIR_Z0 = 1.0
MVE_WIN = {"daily": 504, "monthly": 36}
MVE_SHRINK = 0.5
EVID_WARM = {"daily": 126, "monthly": 12}
for v_, tag in (("mir", "amrwmir"), ("mve", "amrwmve"), ("anchor", "amrwanc")):
    for s_ in ("core3", "core3_junk_x050", "allsig"):
        for freq in ("daily", "monthly"):
            STRATEGIES.append(dict(name=f"{tag}_{s_}_{freq}", kind="amrw", variant=v_, renorm=True, freq=freq, set=s_,
                                   eta=300.0, start=DATA_START, min_tilt=True))

# Added 9 Dec 2026 (user request): 5% predicted-TE versions of EA, AMRW V1, MVE and Anchor on core 3, core 3 +
# standard momentum and all nine screened signals, daily and monthly (tasks 143-166). Everything else unchanged.
TE5 = 0.05
for s_ in ("core3", "plus_mom", "allsig"):
    for freq in ("daily", "monthly"):
        STRATEGIES += [
            dict(name=f"eq_{s_}_{freq}_te5", kind="eq", freq=freq, set=s_, start=DATA_START, te=TE5),
            dict(name=f"amrw_{s_}_{freq}_eta300_te5", kind="amrw", freq=freq, set=s_, eta=300.0, start=DATA_START, te=TE5),
            dict(name=f"amrwmve_{s_}_{freq}_te5", kind="amrw", variant="mve", renorm=True, freq=freq, set=s_,
                 eta=300.0, start=DATA_START, min_tilt=True, te=TE5),
            dict(name=f"amrwanc_{s_}_{freq}_te5", kind="amrw", variant="anchor", renorm=True, freq=freq, set=s_,
                 eta=300.0, start=DATA_START, min_tilt=True, te=TE5)]

# Added 9 Dec 2026 (late morning): MVE (renamed MPMV in the write-up) and Anchor on core 3 + standard momentum at the
# original 2.5% TE, daily and monthly (tasks 167-170), so every method has every signal set.
for freq in ("daily", "monthly"):
    for v_, tag in (("mve", "amrwmve"), ("anchor", "amrwanc")):
        STRATEGIES.append(dict(name=f"{tag}_plus_mom_{freq}", kind="amrw", variant=v_, renorm=True, freq=freq,
                               set="plus_mom", eta=300.0, start=DATA_START, min_tilt=True))

# Added 9 Dec 2026 (user request): monthly AMRW V1 stepping on the average of the last 3 / 6 / 12 monthly marginal
# scores instead of only the latest one (tasks 171-182). 2.5% TE, eta = 300, otherwise identical to amrw_<set>_monthly_eta300.
AVG_KS = (3, 6, 12)
for s_ in ("core3", "plus_mom", "allsig", "core3_junk_x050"):
    for k_ in AVG_KS:
        STRATEGIES.append(dict(name=f"amrwavg{k_}_{s_}_monthly", kind="amrw", variant="avg", avg_k=k_, freq="monthly",
                               set=s_, eta=300.0, start=DATA_START))
