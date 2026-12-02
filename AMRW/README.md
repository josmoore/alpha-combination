# AMRW: Adaptive Marginal-Return Weighting

This folder holds the full portfolio pipeline used for the AMRW study and for every backtest in `../Backtesting Results/`: Equal-Alpha Pooling, OLS and ridge regression weights, and AMRW at daily, weekly, twice-monthly, and monthly rebalancing.

## Method (V1)
At each rebalance, for each signal *j*, two extra portfolios are solved with the weight on *j* moved up and down by
`delta = sum(|c|) / 300`. Their realized active returns give a central-difference gradient
`g_j = (R(c + delta e_j) - R(c - delta e_j)) / (2 delta)`, and the weights update as `c <- max(0, c + eta * g)`,
starting from `c = (1, 1, 1)` in 2000.

* Daily: signal at close t, trade at close t+1, return to close t+2, so the update uses the score from two decisions back.
* Weekly (every 5 sessions), twice-monthly (last session on or before the 15th and month-end), and monthly: the update scores the previous holding block using the sessions realized by the decision date (one decision back).
* eta grid: 30, 100, 300, 1000. Because only the direction of `c` matters to the optimizer, `g(lambda c) = g(c) / lambda`, so eta has little effect. eta = 300 had the best training IR.

## Portfolio construction (shared by all methods)
Clarabel SOCP: maximize `alpha' w` subject to `1'w = 0`, `beta'w = 0`, `w >= -w_b`, and 2.5% predicted tracking error (Barra risk model, Russell 3000 cap-weighted benchmark). Results are gross of costs.

## Files
| File | Purpose |
|---|---|
| `config.py` | Paths, dates, signal sets, eta grid, train/test splits, and the 52 strategy definitions |
| `data.py`, `optimizer.py` | Data loading and the optimizer |
| `adaptive.py` | AMRW update rule |
| `regress.py` | Regression weights (same file as `../Regression/`; needed by `run.py`) |
| `run.py` | Pipeline stages: `alphas`, `obs YEAR`, `regress`, `port N`, `pilot N`, `checks`, `report` |
| `run.sbatch`, `submit.sh`, `fulton.sh` | Slurm submission on Fulton (`bash fulton.sh login`, then `bash fulton.sh submit full`, `freq`, ...) |
| `pilot_check.py`, `probe.py`, `test_local.py` | Checks |
| `report.py`, `charts.py` | Performance tables and charts on Fulton |
| `freq_charts_local.py` | IR-by-rebalancing-frequency charts (`figures/`) |
| `results/amrw_walk_forward.csv` | Train/test IR for every set, frequency, eta, and split |
| `results/eta_scale_check.csv` | Check of the scale-invariance argument |

Signal sets: `core3` (Barra momentum, Barra reversal, ivol), `plus_mom`, and `plus_mom_rev`. Splits: 2010, 2015, 2020.
