# alpha-combination

Signal-combination research for the BYU Silver Fund: how to weight several predicted alphas into one alpha for the
fund's optimizer (long-only, zero predicted beta, 2.5% predicted tracking error against the Russell 3000).

**Start with [`REPORT.md`](REPORT.md)**: the research report (summary, data, method, code structure, results,
limitations and reproduction steps).

**Recommendation:** use all nine screened signals; combine them with AMRW for daily rebalancing, or with MPM
(equal alpha as the fallback) for monthly rebalancing.

## Reproduce the results

```bash
cd "Final Report/main-study"
make reproduce        # local, < 1 minute: rebuilds every results table from final/report_series.csv.gz
make login            # BYU Fulton (set FULTON_USER=<netid> first if you are not josmoore)
make cluster          # full rerun on Fulton: data preparation, all backtests, export, tables
```

`make reproduce` needs only Python 3 with numpy and pandas. A full rerun needs a Fulton account and access to the
`sf-quant` databases; see REPORT.md, Section 4 and Appendix C.

## Contents

| Folder | Contents |
|---|---|
| `Final Report/` | The final study: draft report, all code and result tables behind it (`main-study/`), and the earlier October and November studies. See its README. |
| `Regression/` | Pooled OLS / ridge regressions of excess returns on the core 3 alphas, out-of-sample forecast tests, and a LaTeX write-up. |
| `AMRW/` | First adaptive marginal-return weighting study on the core 3 signals (walk-forward splits, learning-rate check, rebalancing frequency). |
| `Backtesting Results/` | Core 3 train/test backtests of equal alpha, OLS, ridge and AMRW, with the tables and figures for the December 1 slides. |

All research ran on BYU's Fulton cluster with the `sf-quant` data library.
