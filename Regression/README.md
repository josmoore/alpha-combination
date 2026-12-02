# Regression: do regression-based signal weights predict future returns?

Code behind the report `report/main.tex` (PDF built in Overleaf).

## What it does
1. **Data** (`run.py alphas`, `run.py obs YEAR`): loads sf-quant predicted alphas for 2000–2025 and builds, for every signal date,
   each stock's alphas, Barra predicted beta, and excess return `y = r − β(t−1)·r_benchmark`
   (benchmark = cap-weighted Russell 3000 universe from the prepared Black-Litterman panels).
2. **Regressions** (`run.py regress`, math in `regress.py`): pooled panel OLS and ridge of excess return on the three core alphas,
   refitted every day (next-day return) and every month-end (next-month compounded return), with three windows:
   expanding since 2000, rolling 5 years, exponential decay with a 3-year half-life. Fits use only labels realized by the
   decision date. Ridge penalty (shrink to 0) chosen on 2000–2004 data so coefficients are half the OLS size.
3. **Forecast tests** (`forecast_slopes.py`): for each date and each of the 6 OLS regressions, the cross-sectional
   Fama–MacBeth slope of realized on predicted excess return and the rank IC (Spearman).
4. **Rolling t-statistics** (`rolling_tstat_local.py`): Newey–West t-statistics (5 lags daily, 2 monthly) over rolling
   2-year windows (504 days / 24 months) and the charts in `report/figures/`.
5. **Coefficient charts** (`fits_export.py` → `coef_charts_local.py`).

`test_local.py` checks the regression math against direct least squares on synthetic data (`python3 test_local.py`).

## How to reproduce
From this folder on a Mac (Fulton paths are set in `fulton.sh`, `run.sbatch`, `submit.sh`):
```
bash fulton.sh login            # password + Duo; stays open 8 hours
bash fulton.sh submit regress   # alphas -> observations -> fits + diagnostics (Slurm), downloads results
bash fulton.sh slopes           # per-date FM slopes and rank ICs -> results/report/forecast_tests_ols.csv
bash fulton.sh fits             # OLS coefficients -> results/report/fits_ols.csv
python3 rolling_tstat_local.py  # rolling NW t-statistics + charts -> results/charts/
python3 coef_charts_local.py    # coefficient charts -> results/charts/
```
`results/` here holds a snapshot of the small outputs used in the report (ridge penalties, per-date forecast tests,
rolling t-statistics). Raw data and parquet outputs are not committed.

`run.py` also contains the portfolio backtest stages (`port`, `pilot`) shared with the AMRW and backtesting work;
`optimizer.py` and `adaptive.py` are imported there.
