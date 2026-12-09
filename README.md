# alpha-combination

Signal-combination research for the BYU Silver Fund: how to weight several predicted alphas
(Barra momentum, Barra reversal, idiosyncratic volatility, and others) into one expected-return
signal for a mean-variance portfolio.

| Folder | Contents |
|---|---|
| `Regression/` | Pooled OLS / ridge regressions of excess returns on the alphas (expanding, 5-year rolling, 3-year half-life; daily and monthly), out-of-sample forecast tests (rank IC, Fama–MacBeth slope, Newey–West t-statistics), and the LaTeX report. |
| `AMRW/` | Adaptive Marginal-Return Weighting (to be added). |
| `Final Report/` | Draft report (Dec 2026) with all code and result tables behind it; see its README. |
| `Backtesting Results/` | Portfolio backtests and results (to be added). |

All research runs on BYU's Fulton supercomputer with the `sf-quant` data library. Each folder's README lists the exact steps.
