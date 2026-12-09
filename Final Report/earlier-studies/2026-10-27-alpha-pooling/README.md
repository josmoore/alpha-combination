# Alpha combination experiment

**Status: completed partial run, 2026-10-27; performance figures revised
2026-10-28.** This folder contains the
auditable source, measured results, 16 PNG charts, and a two-page PDF. The
production `sf-quant` database is on the BYU cluster. All 140 annual optimizer
files were produced, and the constraint audit passed. There are 2,323 test
signal dates. The last next-session return ends on 2025-10-16.
The PDF uses short sentences, active language, and defined technical terms
in the style of ASD-STE100. It has not passed a certified check against the
standard's full controlled dictionary.

The cumulative performance PNGs show log growth relative to the Russell
3000: on each date, add `log(1 + portfolio_return) - log(1 + benchmark_return)`.
The y-axis is in log points, not percent. The daily and weekly strategy
comparison charts and the mandate-versus-reference charts use this definition.
Their legends show each portfolio's full-sample information ratio (IR) for
the chart's trading schedule and constraint setting.
The three mandate-versus-reference panels share one vertical scale. The two
`all_portfolios_*.png` charts place all six portfolios on one set of axes.
The annual active returns and information ratios in the tables remain based on
arithmetic daily active returns.

## Measured results

The table shows information ratio (IR) under the long-only total-portfolio
mandate. The main valuation uses source stock returns and the documented 0%
assumption when a held stock has no next-session return.

| Method | Daily IR | Weekly IR | Daily realized TE | Daily IR with ±50% stock-return cap |
| --- | ---: | ---: | ---: | ---: |
| Equal Portfolios | 0.48 | 0.38 | 2.75% | -0.19 |
| Equal-Signal Alpha Pooling | 1.00 | 0.69 | 6.54% | 0.54 |
| Ridge-Weighted Alpha Pooling | 0.87 | 0.63 | 5.91% | 0.34 |

The cap check uses the same weights and all dates. It changes the valuation
on about 920 dates for each daily mandate portfolio. This large change in IR
means the source returns and the ability to trade the extreme-return stocks
need review before the results support a portfolio choice. Daily one-way
turnover is 44.4, 47.6, and 59.8 times portfolio value per year for the three
methods, respectively. No trading costs are included. The 2.5% limit is a
predicted-risk cap; realized TE in the table can exceed it.
The 0% missing-return assumption affects 835-836 dates in the daily mandate
series. Excluding affected dates gives daily IRs of 0.41, 0.96, and 0.76 for
Equal Portfolios, Equal-Signal Alpha Pooling, and Ridge-Weighted Alpha Pooling. This check also changes the sample.

Equal Portfolios used less predicted risk: its daily target portfolios averaged
1.49% predicted TE and reached at most 1.64%. Equal-Signal Alpha Pooling and
Ridge-Weighted Alpha Pooling used about 2.5%. The reference portfolios without total long-only had higher raw
IRs, but their turnover was much higher. See `results/summary.csv` and the
mandate-versus-reference PNGs for exact values.
In `results/constraint_audit.csv`, the largest mandate residuals are
4.93e-12 for active investment and 7.26e-12 for active beta. The maximum
mandate predicted TE is 2.5000233%, a 0.0000233 percentage-point numerical
overshoot. The minimum total holding is -8.83e-13, numerical zero.

The cluster tables were checked on 2026-10-27. They have a gap after
2025-10-16 and before July 2026. The user authorized a partial backtest to
the 2025-10-16 close. `cluster_prepare.sbatch` fixes the last signal date at
2025-10-15, so its forward return ends on 2025-10-16.
The risk model is also absent from 2025-07-07 through 2025-07-23. At the
user's direction, these dates are omitted from portfolio performance. The
exact omitted dates are written to `data/omitted_dates.csv`. Annual metrics
use observed dates only. A weekly portfolio restarts at the first date after
the gap; no unmeasured position is carried across it.
Some stocks held on a signal date have no return in the next day's asset
table. At the user's direction, the main result assigns a 0% return to those
stocks. `results/missing_return_exposure.csv` records the affected portfolio
and benchmark weight on each date. `results/missing_return_sensitivity.csv`
reports metrics after excluding affected dates. This sensitivity changes the
sample and is not a corrected delisting-return series.
The completed run also includes two checks for extreme next-session stock
returns. `cap_sensitivity.py` keeps all daily trade dates and weights but caps
each stock return at plus or minus 50% before valuation. It verifies that its
uncapped calculation reproduces the main daily active return. This is a
diagnostic, not a corrected source return. `outlier_sensitivity.py` omits any
date when an investable stock has an absolute return above 50%, even if the
portfolio did not hold that stock. That broad date-exclusion check changes the
sample substantially and must not be read as a clean corrected backtest.

## Source and signal definitions

Use the existing `sf-quant` alpha table. The pipeline defines each usual alpha
as `score * 0.05 * specific_risk`. It first divides Barra `specific_risk` by
100, so the alpha is in decimal return units. `score` is the cross-sectional
z-score of the signal on each date. `barra_reversal` clips its z-score to
[-2, 2] and sets alpha to zero when the clipped score is 2 and its volume
score is at least 2. The five selected signals are `ivol`, `momentum`,
`barra_momentum`, `reversal`, and `barra_reversal`. The two momentum and two
reversal formulas are in the linked `pipelines/signals.py` source.

The [signal source](https://github.com/BYUSilverFund/sf-data-pipelines-quant/blob/main/pipelines/signals.py)
defines the five raw signals as follows. Each is scored across stocks on its
date before the alpha scaling above.

| Signal | Raw value before the date's z-score |
| --- | --- |
| `momentum` | Sum of 230 daily log returns, shifted 22 stock observations. |
| `barra_momentum` | Sum of 230 log Barra specific returns divided by their 230-day standard deviation, shifted 21 observations. |
| `reversal` | Negative sum of 22 daily log returns. |
| `barra_reversal` | Negative five-observation exponentially weighted mean of Barra specific return, shifted one observation. Its z-score is clipped to [-2, 2], then the high-volume adjustment above can set alpha to zero. |
| `ivol` | Negative one-observation-lagged Barra specific risk. |

The IVOL alpha still uses the current date's Barra specific risk as its scale
factor. This specific risk is a model forecast; it is not a realized
volatility estimate calculated in this folder.

## Comparison

| Name | Construction |
| --- | --- |
| Equal Portfolios | Optimize each of the five alphas under the mandate at 2.5% predicted tracking error. Average the five active weight vectors. |
| Equal-Signal Alpha Pooling | Average the five alphas with coefficients of 0.2. Optimize once under the mandate at 2.5%. |
| Ridge-Weighted Alpha Pooling | Fit prior-centered ridge on date-demeaned next-day stock returns. Multiply each current alpha by its latest monthly coefficient. Optimize once under the mandate at 2.5%. |
| Reference | Repeat each construction without `LongOnly`, retaining zero active investment, zero active beta, and the 2.5% risk cap. |

The result CSVs retain the stable keys `control_1`, `control_2`, and `method_2`
for these three named methods, in the order shown above. Only display names
changed; weights and performance values did not.

The training window is 2000-01-01 through 2016-06-30. The requested
out-of-sample window is 2016-07-01 through 2026-06-30. The authorized partial
run ends with the return on 2025-10-16. Training exceeds the requested first ten
years of training and follows the specified July 2016 start. No control
performance is reported for the training window. The initial ridge fit uses
only training observations. Each later fit occurs at the first trade date of
a month and uses labeled observations from earlier signal dates. Monthly fits
are chosen because a five-parameter ridge solve is small; the run records
elapsed fit time so that the compute cost can be checked.
The final signal date of each month is excluded from ridge training because
its next-session return is not known before the next month's first trade.
For a dated partial run, set both `ALPHA_TEST_END` and `ALPHA_RUN_NAME` before
every stage. Its files then go under `runs/<ALPHA_RUN_NAME>/` and cannot be
mistaken for a complete run. The default remains the requested end date.

The prior is one for each coefficient. The penalty strength is fixed at 0.1
times the mean diagonal of the expanding training Gram matrix. This is a
documented provisional economic prior, not a claim that all signals have equal
empirical skill. Change `config.py` before a production run if the team has
stronger assumptions. Changing priors after seeing the test results invalidates
the out-of-sample claim.

The Slack backtester tutorial saved from the chat uses
`sf_backtester.BacktestDynamicRunner` with `active_weights=True`, the exact
constraint names above, and the `sf-quant` risk model. The cluster's older
checkout at commit `133c302` requires an `initial_gamma` argument that the
installed `sf-quant` does not accept. This run uses the compatible Slack
revision `6b5f1f8`, installed from a recorded source copy under `vendor/`.
The tutorial's Part B pairs a
date's weights with the next observed asset return (`shift(-1)`). The
experiment calls this one-day forward result **lag 0** to match that example.
The installed NumPy version returns the tracking-error dual value as a
one-element array. One 2020 reference run also failed with a numerical error
in CLARABEL. The matching `sf-quant` source is copied to
`vendor/sf-quant-compatible` on the cluster with both changes in
`sf_quant_compat.patch`: convert the dual array to a scalar, and retry a
failed CLARABEL solve with SCS on the same objective and constraints. The
original `sf-quant` checkout is untouched. All resulting weights still pass
the constraint audit before any performance result is reported.
This assumes that date-t signals can be traded at date-t close. If the source
signals are published after that close, use the next executable price and
shift the return window before treating the result as implementable.
Daily rebalancing uses every trading date. Weekly rebalancing uses the last
trading date of each week and holds the total portfolio until the next
rebalance; weights drift with returns between trades. Beta neutrality and the
2.5% ex-ante risk cap are checked at rebalance, not promised between weekly
trades. Total holdings stay nonnegative after an ordinary return above -100%.

## Run on the cluster

Place this folder in `/home/josmoore/backtester-2026/alpha-combination/`, next
to `sf-quant` and `sf-backtester`. From `backtester-2026`, activate its `.venv`
and load the existing `.env`. The code reads `ROOT` and `DATABASE`; it does
not copy credentials into outputs. SLURM email notifications are disabled.
The run environment uses the Slack backtester source at the recorded revision
and a copy of `sf-quant` with the one-line compatibility patch. The copies
are under `alpha-combination/vendor/` on the cluster. Install those exact
copies, plus the report packages, into the project environment.
Run the data preparation on an allocated compute node because the annual
source tables are large. The `submit` stage uses SLURM for optimizer jobs.

```bash
cd /home/josmoore/backtester-2026
source .venv/bin/activate
set -a; source .env; set +a
uv pip install -e alpha-combination/vendor/sf-quant-compatible \
  -e alpha-combination/vendor/sf-backtester reportlab matplotlib
python alpha-combination/experiment.py check
python alpha-combination/experiment.py prepare
python alpha-combination/experiment.py fit
python alpha-combination/experiment.py inputs
python alpha-combination/experiment.py submit
```

For the authorized partial run, submit `cluster_prepare.sbatch` with `sbatch`
from a login shell. Export `ALPHA_TEST_END=2025-10-15` and
`ALPHA_RUN_NAME=through-2025-10-16` for subsequent `submit` and `analyze`
commands. `submit` starts SLURM jobs and returns before they finish. Check the job
queue and logs. When every expected yearly weight file is present, run:

```bash
python alpha-combination/experiment.py analyze
```

Copy the generated `results/` directory to this folder for review. The
analysis stage must fail on missing weights, dates, or benchmark mass. It
records any missing stock returns and applies the documented 0% assumption.
This prevents a partial cluster run from producing apparently complete results.

The run creates `data/ridge_coefficients.csv`, `data/ridge_fit_profile.json`,
`results/summary.csv`, `results/constraint_audit.csv`,
`results/transfer_coefficients.csv`, `results/daily_returns.csv`,
`results/missing_return_exposure.csv`, `results/missing_return_sensitivity.csv`,
`results/predicted_tracking_error.csv`,
`results/capped_stock_return_sensitivity.csv`,
`results/capped_stock_return_daily_returns.csv`,
`results/return_outlier_dates.csv`, `results/return_outlier_sensitivity.csv`,
`results/alpha_combination_report.pdf`, and PNGs in `results/figures/`.
After the optional sensitivity jobs, use `python experiment.py report` with
the same dated environment variables to refresh the PDF and the transfer
coefficient chart without repeating optimization.
Use `python experiment.py redraw-figures` to recreate the six cumulative
performance PNGs and the PDF from saved `results/daily_returns.csv`. This stage
does not rerun the portfolio engine.

## Review order

The `source-code/` folder and `source-code.zip` contain a source-only copy of
the experiment scripts, the Slack backtester, the signal pipeline, the patched
and original `sf-quant` sources, and supporting research scripts. Read
`source-code/README.md` for the layout and recorded revisions. The
`MANIFEST.sha256` file checks each source file. Run
`python package_code_review.py` to rebuild the bundle from the recorded local
source checkouts. Market data, portfolio weights, and credentials are excluded.

1. Read `config.py` for dates, prior values, risk cap, and constraints.
2. Read `experiment.py` from `check` through `analyze`. Each stage writes
   files under `data/`, `inputs/`, `weights/`, or `results/`.
3. Read `sf_quant_compat.patch`, the six `cluster_*.sbatch` scripts,
   `cap_sensitivity.py`, `outlier_sensitivity.py`, and `test_core.py`. These
   show the compatibility changes, run helpers, sensitivities, and checks.
   The Slack backtester and `sf-quant` dependencies retain the source versions
   listed below.
4. Inspect the coefficient history before reviewing returns. It must change
   only at month starts and use data from earlier signal dates.
5. Check all annual weight files and the diagnostics before citing any result.
6. Review the comparison table and PNG files. The information ratio is annual
   mean active return divided by annualized standard deviation of active
   return. The transfer coefficient is defined in `experiment.py` as the
   ratio of predicted active-return-per-unit-risk to the matched reference.

The five local unit checks and the end-to-end smoke check passed. They checked
date-demeaned regression statistics, weekly holding drift, result tables,
log-relative chart math, figure generation, and PDF generation. They did not use BYU returns or
optimize a real portfolio.

## Source versions inspected

- `sf-data-pipelines-quant`: `604784b72d06b2719e3e97c73f1134b0ea892b8a`
- Slack backtester used for this run: `6b5f1f879d9d01b1446fafa26b55b6f43f0e1915`
- Incompatible older cluster checkout (not used): `133c302524aea9503431ec26ca3172613e607dd9`
- `sf-quant` local copy: `02fecf88f5983de4c1bf6e229fac9a81c3d766d1`
- `sf-quant` run copy: same commit plus `sf_quant_compat.patch`

## Interpretation limits

Equal Portfolios has predicted tracking error no greater than 2.5% if each member
has at most 2.5%, by the triangle inequality. It need not be strictly lower:
perfectly aligned holdings can retain 2.5%. Realized tracking error can differ
from model risk. The equal-alpha and ridge methods can have different
portfolio weights even when coefficients appear similar because the optimizer
uses the cross-sectional alpha vector and active constraints.
The analysis recalculates the predicted tracking error of Equal Portfolios each date with
the same `sf-quant` factor model used by the optimizer. It records all three
methods in `predicted_tracking_error.csv` and the maximum at rebalance in
`summary.csv`.
