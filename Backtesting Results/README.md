# Backtesting Results: Comparing Signal-Weighting Methods

Compares the four weighting methods (Equal-Alpha Pooling, OLS, ridge, AMRW) on the core-3 signals, with daily and monthly rebalancing, over two training/test periods:

* Training period 1: 2005-2014, test 2015 to July 2025
* Training period 2: 2005-2019, test 2020 to July 2025

The regression window (5-year rolling, 3-year half-life, expanding) and the AMRW eta are chosen by training IR. The expanding window and eta = 300 won in every case.

The write-up is `report/methods.tex` (figures in `report/figures/`).

## Files
| File | Purpose |
|---|---|
| `combo_export.py` | Runs on Fulton (`bash fulton.sh combo` from the `AMRW/` pipeline); exports daily series and weights for every method to `results/report/combo_series_core3.csv` (about 20 MB, not committed) |
| `combo_report_local.py` | Selects each method per period and frequency, writes `results/combo_results.csv` and the five report figures |
| `extra_stats.py` | Train/test statistics for the slide table (`results/train_test_stats_core3.csv`) |
| `tables_local.py`, `train_test_table_local.py` | Slide tables (`figures/slide_table_train_test_core3.png`) |
| `results/performance.csv` | Full-sample performance of all 52 strategies |

The scripts import `config.py` from `../AMRW/`; run them from that folder, e.g. `cd ../AMRW && python "../Backtesting Results/combo_report_local.py"`.

## Headline results (test-period IR)
| | TP1 daily | TP1 monthly | TP2 daily | TP2 monthly |
|---|---|---|---|---|
| Equal-Alpha Pooling | -0.07 | -0.71 | 0.14 | -0.14 |
| OLS | 0.24 | -0.61 | 0.36 | -0.78 |
| Ridge | 0.22 | -0.63 | 0.35 | -0.83 |
| AMRW | 0.27 | -0.29 | 0.40 | -0.14 |
