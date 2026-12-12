# Research Report

**Project Title:** Combining Alpha Signals Under the Fund's Portfolio Constraints
**Author(s):** Joseph Moore, Corbin Wilkie
**Date:** December 11, 2026
**Version:** 1.0

---

## 1. Summary

The Silver Fund optimizer needs one alpha for each stock, but the quant team has several signals. This project finds the best way to combine those signals into one alpha under the fund's real mandate: a long-only portfolio, zero predicted active beta, and 2.5% predicted tracking error against the cap-weighted Russell 3000.

We compared four combination methods on three signal sets, with daily and monthly rebalancing, from January 2000 to July 3, 2025:

- **Equal alpha (EA):** each signal gets a weight of 1.
- **Adaptive marginal-return weighting (AMRW):** each period, the method tilts each signal weight up and down, measures the change in realized active return of the constrained portfolio, and moves the weights a small step in that direction.
- **Marginal-portfolio mean-variance (MPM):** treats the AMRW tilt scores as asset returns and sets the weights by shrunk mean-variance optimization.
- **Anchor:** AMRW with a pull toward the weights from a ridge regression.

The signal sets are the core 3 (Barra momentum, Barra reversal, idiosyncratic volatility), the core 3 plus momentum, and all nine signals that pass a long-short screen on 2000–2019 data.

**Conclusions:**

- Use all nine screened signals. For every method and both frequencies, the nine-signal set has the highest IR, and it has the lowest turnover per unit of return.
- With daily rebalancing, use AMRW. It beats EA by 8.7% a year (Newey–West t = 7.3) and keeps a gain of 6.5% a year after 2020 (t = 2.0).
- With monthly rebalancing, use MPM, with EA as the fallback. MPM has the most stable monthly IR, but its gain over EA is not significant (t = 1.5).
- Do not use the core 3 alone. Every daily core-3 strategy breaks even at a one-way cost of 5 bps or less.

### Key Metrics

| Metric | Value | Notes |
|---|---|---|
| Primary Metric | Daily AMRW, all nine signals: IR 1.92 (2.16 for 2000–2019, 1.14 for 2020–2025) | EA on the same signals: IR 1.12 (1.27, 0.54). Gross of costs. |
| Secondary Metric | Monthly MPM, all nine signals: IR 0.71 (0.72 for 2000–2019, 0.65 for 2020–2025) | EA on the same signals: IR 0.45 (0.38, 0.66). Gross of costs. |
| Other | Break-even one-way cost: 25.5 bps (daily AMRW), 35.3 bps (monthly MPM). Net IR at 10 bps: 1.17 and 0.51. | Linear cost per unit of one-way turnover. Net IR after 2020 at 10 bps: 0.63 and 0.49. |

---

## 2. Data Requirements

**Sources**

- `sf-quant` production database: the assets table (returns, market cap, Russell membership, Barra predicted beta and specific risk), signal scores (`load_scores`) and production alphas (`load_alphas`).
- Barra factor risk model through `sf-quant`, for the optimizer's tracking-error constraint.
- `sf-quant` research database (CRSP daily returns), to recover missing stock returns by CUSIP.

**Rate of Availability**

- Daily. The signal is observed at the close of day t, the portfolio trades at the close of day t + 1, and it earns the return to the close of day t + 2.
- The study period is January 2000 to July 3, 2025. July 7–23, 2025 has no risk model, so later dates are not used.

**Inputs Required**

- Universe: `in_universe` (Russell 1000 + Russell 2000). Benchmark: cap-weighted universe.
- For each stock and day: return, market cap, predicted beta, specific risk, and the alpha of each signal.
- Signals: `reversal`, `barra_reversal`, `momentum`, `barra_momentum`, `ivol` (from `sf-quant`); `bab`, `bma_rev`, `qmj`, `path_area` (built in this project). `delev` and `illiq` were also candidates; `delev` has no data and `illiq` fails the screen.

**Preprocessing**

- `data_prep/prepare_history.py` builds yearly panels with the trade timing above and a dated cap-weighted benchmark.
- `data_prep/recover_returns.py` recovers missing returns from CRSP. A return that stays missing is set to 0%.
- Alphas follow the production recipe: alpha = z-score × 0.05 (IC) × Barra specific risk.
- Signal screen: each candidate runs alone as a long-short, zero-beta, 1%-TE portfolio on 2000–2019. Signals with IR > 0 survive (`results/survivors.json`).

---

## 3. Approach / System Design

**Concept.** Weights that predict returns best are not always the weights that make the best long-only portfolio. A long-only constraint removes most short positions, so a signal whose value is in its shorts loses value. Thus, we judge each signal by its marginal value in the constrained portfolio, not by its forecast accuracy.

**Model.** The combined alpha is the weighted sum of the signal alphas, alpha = Σ cₖ · alphaₖ. The optimizer (Clarabel, second-order cone) maximizes alpha'w with these constraints: full investment, zero predicted active beta, no short positions (w ≥ −benchmark weight), and 2.5% predicted tracking error.

**Algorithms.**

- *EA:* cₖ = 1 for each signal.
- *AMRW:* on each rebalancing date, the method solves the portfolio with each cₖ tilted up and down. After the holding period, it computes the central-difference score gₖ from the realized active returns of the tilted portfolios. Then it updates c ← max(0, c + η·g), with η = 300 and a tilt size of Σ|c|/300. The weights start equal.
- *MPM:* μ and S are the mean and covariance of the last 504 daily (36 monthly) score vectors. S is shrunk 50% toward its diagonal. The weights are c = max(0, S⁻¹μ), rescaled to sum to the number of signals. The weights stay equal until 126 daily (12 monthly) scores exist.
- *Anchor:* the AMRW step plus a pull toward K × (positive ridge-regression shares). The pull has a half-life of 63 days (3 months).

**Design decisions and tradeoffs.**

- We optimize the portfolio objective directly (as in parametric portfolio policies) instead of fitting a return model. The cost is more optimizer solves per day, one pair for each signal.
- The weights cannot go below zero. Signed weights help daily results but give noise signals more weight.
- The signal screen uses only 2000–2019 data, so 2020–2025 is a held-out period for the signal choice.
- Results are gross of costs. We give break-even costs and net IRs from a linear cost model instead of a cost-aware optimizer.

---

## 4. Code Structure

This is not a single-signal project, so it uses its own layout. The final study is in `Final Report/main-study/`:

```
alpha-combination/
├── REPORT.md                          this report
├── README.md                          repository guide
├── Final Report/
│   ├── report/                        draft report (PDF, Word)
│   ├── main-study/                    code and results for every number in this report
│   │   ├── Makefile                   reproduction targets (below)
│   │   ├── data_prep/                 data:    prepare_history.py, recover_returns.py, bl_math.py
│   │   ├── config.py                  src:     every strategy as a numbered task; constants
│   │   ├── data.py, optimizer.py      src:     data loading; constrained optimizer
│   │   ├── adaptive.py, run.py        src:     AMRW / MPM / Anchor updates; backtest loop and stages
│   │   ├── sigbuild.py, bab.py        src:     extra signals (bma_rev, path_area, qmj, ...) and BAB
│   │   ├── select_signals.py          src:     long-short screen -> results/survivors.json
│   │   ├── fulton.sh, submit.sh,      scripts: upload, submit Slurm stages, wait, download
│   │   │   run.sbatch
│   │   ├── gdoc_tables_local.py       scripts: performance and weight-share tables
│   │   ├── cost_table_local.py        scripts: turnover, break-even and net IR
│   │   ├── final/                     results: report_series.csv.gz (daily series), gdoc_perf.csv,
│   │   │                                       gdoc_weights.csv, costs.csv
│   │   └── results/                   results: survivors.json, report/screen_results.csv
│   └── earlier-studies/               October and November studies (see their READMEs)
├── Regression/, AMRW/, Backtesting Results/   earlier work on the core 3 signals
```

**Steps** (run in `Final Report/main-study/`):

1. **Rebuild the report tables without the cluster:** `make reproduce`. This reads `final/report_series.csv.gz` (the daily series of the 24 report strategies) and writes `final/gdoc_perf.csv`, `final/gdoc_weights.csv` and `final/costs.csv`.
2. **Log in to Fulton:** `make login`. If you are not `josmoore`, first run `export FULTON_USER=<netid>`. If your `sf-quant` checkout or Python environment is in another place, also set `SF_QUANT_SRC` and `SF_PYTHON`.
3. **Prepare the data:** `make prep`.
4. **Run the backtests, in order:** `make base`, `make bab`, `make junk`, `make ridge`, `make signals`, `make fixes`, `make pm25`. Each target submits a Slurm stage, waits for it, and downloads the results. Each step uses the output of the steps before it.
5. **Export and rebuild the tables:** `make export reproduce`.

`make cluster` runs steps 3 to 5 in order.

---

## 5. Results / Evaluation

All results: long-only, zero predicted beta, 2.5% predicted TE, gross of costs, January 2000 to July 3, 2025. IR = annualized mean / annualized standard deviation of daily active return. t = Newey–West t-statistic (5 lags) of the daily return difference against EA. Source: `final/gdoc_perf.csv`.

**Signal screen** (long-short, zero beta, 1% TE, 2000–2019; `results/report/screen_results.csv`)

| Signal | IR | Kept |
|---|---|---|
| barra_reversal | 2.83 | Yes |
| reversal | 2.35 | Yes |
| ivol | 1.18 | Yes |
| qmj | 1.08 | Yes |
| bab | 0.92 | Yes |
| bma_rev | 0.78 | Yes |
| barra_momentum | 0.36 | Yes |
| momentum | 0.35 | Yes |
| path_area | 0.20 | Yes |
| illiq | −0.68 | No |

**Daily rebalancing**

| Signal set | Method | IR 2000–2019 | IR 2020–2025 | IR full | vs. EA, % a year (t) |
|---|---|---|---|---|---|
| All nine | EA | 1.27 | 0.54 | 1.12 | – |
| All nine | **AMRW** | **2.16** | **1.14** | **1.92** | **+8.7 (7.3)** |
| All nine | MPM | 1.96 | 0.16 | 1.60 | +3.4 (3.9) |
| All nine | Anchor | 1.95 | 0.69 | 1.70 | +4.1 (4.3) |
| Core 3 + momentum | EA | 1.01 | 0.27 | 0.80 | – |
| Core 3 + momentum | AMRW | 1.79 | 0.39 | 1.31 | +2.6 (4.1) |
| Core 3 + momentum | MPM | 1.67 | 0.51 | 1.31 | +2.3 (3.6) |
| Core 3 + momentum | Anchor | 1.64 | 0.61 | 1.32 | +2.1 (3.9) |
| Core 3 | EA | 1.21 | 0.14 | 0.88 | – |
| Core 3 | AMRW | 1.80 | 0.40 | 1.33 | +2.3 (4.3) |
| Core 3 | MPM | 1.38 | −0.09 | 1.05 | +0.4 (0.7) |
| Core 3 | Anchor | 1.55 | 0.57 | 1.25 | +1.5 (2.8) |

**Monthly rebalancing**

| Signal set | Method | IR 2000–2019 | IR 2020–2025 | IR full | vs. EA, % a year (t) |
|---|---|---|---|---|---|
| All nine | EA | 0.38 | 0.66 | 0.45 | – |
| All nine | AMRW | 0.76 | 0.33 | 0.65 | +0.7 (1.5) |
| All nine | **MPM** | **0.72** | **0.65** | **0.71** | **+0.8 (1.5)** |
| All nine | Anchor | 0.68 | 0.52 | 0.62 | +1.0 (1.6) |
| Core 3 + momentum | EA | 0.09 | 0.32 | 0.15 | – |
| Core 3 + momentum | MPM | 0.33 | 0.23 | 0.31 | +0.5 (0.9) |
| Core 3 | EA | −0.10 | −0.14 | −0.11 | – |
| Core 3 | Anchor | 0.08 | 0.13 | 0.09 | +0.6 (1.2) |

**Turnover and costs** (`final/costs.csv`)

| Strategy | Turnover, % a day | Break-even (bps) | Net IR at 10 bps, full | Net IR at 10 bps, 2020–2025 |
|---|---|---|---|---|
| Daily, all nine, AMRW | 20.4 | 25.5 | 1.17 | 0.63 |
| Daily, all nine, EA | 16.1 | 10.9 | 0.09 | −0.47 |
| Daily, core 3, AMRW | 43.9 | 4.7 | −1.48 | −1.38 |
| Daily, core 3, EA | 31.3 | 3.7 | −1.49 | −1.45 |
| Monthly, all nine, MPM | 2.5 | 35.3 | 0.51 | 0.49 |
| Monthly, all nine, EA | 2.4 | 22.6 | 0.25 | 0.49 |

**Mean weight shares, all nine signals** (|cₖ| / Σ|c|; `final/gdoc_weights.csv`)

| Group | Daily AMRW | Monthly AMRW | Monthly MPM |
|---|---|---|---|
| Fast reversal (reversal, barra_reversal) | 0.46 | 0.21 | 0.17 |
| Slow reversal (bma_rev) | 0.04 | 0.22 | 0.18 |
| Low risk and quality (ivol, bab, qmj) | 0.44 | 0.43 | 0.45 |
| Momentum (momentum, barra_momentum, path_area) | 0.06 | 0.14 | 0.20 |

---

## 6. Performance Discussion

**Strengths**

- Daily AMRW on nine signals beats EA by a large amount, and the gain is significant before and after 2020. It beats EA in 81% of calendar years.
- More signals decrease turnover, because trades from different signals offset each other. Daily EA turnover falls from 31% a day (core 3) to 16% (nine signals), and the break-even cost rises from 4 bps to 11 bps.
- The weights agree with economic theory. Short-term reversal (liquidity provision) gets most weight at a daily frequency and little at a monthly frequency. Low-risk and quality signals keep a stable share. The momentum signals share a small allocation.

**Weaknesses**

- About 32% of the lead of AMRW over EA comes from two crises: September 2008 to June 2009 and February 15 to May 31, 2020. Without these windows, the daily AMRW IR is 1.67 (EA: 1.14).
- Monthly gains over EA are not significant. With monthly rebalancing, AMRW gets about 21 times fewer scores than with daily rebalancing, and it gave a pure-noise signal up to 49% of the weight in a test.
- Every IR falls after 2020.

**Sensitivity**

- AMRW is scale-invariant in c, so η sets only how long the equal starting weights matter. Results for η from 30 to 1000 are similar.
- Results are gross of costs. At 10 bps one-way, only the nine-signal strategies keep a positive net IR.

---

## 7. Limitations

- Realized tracking error is above the 2.5% target for every method (3.9% for daily EA to 6.8% for daily AMRW on nine signals).
- The cost model is linear in turnover. It does not include market impact, and it assumes fills at the close.
- The noise-signal test used one random draw.
- The team tested many variants over the project, so some results can be lucky.
- Missing stock returns that CRSP cannot recover are set to 0%.
- The benchmark is a cap-weighted proxy of the Russell 3000 from `sf-quant` membership, not official index returns.

---

## 8. Future Work

- Calibrate the predicted TE target so that realized TE is near 2.5%, then run the selected methods again.
- Add a cost-aware optimizer (a turnover penalty or no-trade band) and a nonlinear cost model.
- Paper-trade the selected method next to EA before the fund changes its live process.
- Test a stricter signal screen (for example t > 2) and more noise-signal seeds.
- Compute the combination weights in `sf-data-pipelines-quant` so that production uses the same code.

---

## Appendix (Optional)

### A. Additional Results

- `Final Report/report/` holds the full draft report, with the economic intuition, robustness checks and appendices.
- `final/gdoc_perf.csv` has 2000–2019, 2020–2025 and full-period IR, active return, TE, annual turnover and the difference against EA (full period and after 2020) for all 24 strategies.
- `Final Report/earlier-studies/` holds the October and November studies: alpha pooling, train/test ridge, marginal tilts and the first AMRW study.

### B. Experimental Details

- Task numbers (`config.py`, `STRATEGIES`): EA and AMRW on core 3 and core 3 + momentum are in tasks 0–41; the screen is tasks 102–112; EA and AMRW on all nine signals are tasks 113 and 114 (daily) and 119 and 120 (monthly); MPM, Anchor and MIR on core 3 and all nine signals are tasks 125–142; MPM and Anchor on core 3 + momentum are tasks 143–146.
- AMRW: η = 300, tilt = Σ|c|/300, weights floored at 0. Daily AMRW scores the portfolio two decisions back; monthly AMRW scores the previous month through its last realized session.
- MPM: window 504 days / 36 months, 50% diagonal shrinkage, 126 days / 12 months of equal weights.
- Anchor: ridge shares from expanding-window ridge fits on the same signals (`regjunk.py`); pull half-life 63 days / 3 months.

### C. Reproducibility Notes

- `make reproduce` in `Final Report/main-study/` rebuilds every table in Section 5 from the committed daily series in less than a minute. It needs only Python 3 with numpy and pandas. The rebuilt `gdoc_perf.csv` matches the report to 1e-9.
- A full rerun needs a BYU Fulton account and access to the `sf-quant` production and research databases. The code reads the database through `sf-quant` with `sfd.env(root=$HOME, database=...)`.
- Environment variables: `FULTON_USER` (default `josmoore`), `FULTON_DIR` (default `q-bot/research-20261201`), `SF_QUANT_SRC` (default `$HOME/libraries/sf-quant/src` on Fulton), `SF_PYTHON` (default `$HOME/sf-quant-comb-alphas/.venv/bin/python`), `ADAPT_PREP` (location of the prepared panels).
- Raw daily holdings and per-strategy `daily.parquet` files are not in the repository because they are too large. `make export` downloads the full daily series (`results/report/junk_series.csv`, about 175 MB).
