# Final Report: Combining Alpha Signals for the BYU Silver Fund (draft, 9 Dec 2026)

This folder holds the draft report and all code and result tables behind its numbers, so the work can be reviewed by hand.
All backtests ran on BYU's Fulton cluster with the `sf-quant` data library and the fund's optimizer conventions.
Raw data, per-day strategy output (`*.parquet`) and logs are not included (too large; they live on Fulton under
`~/q-bot/<study>/results/`). The daily active-return series of the 24 strategies in the report are included
(`main-study/final/report_series.csv.gz`), so every results table can be rebuilt without the cluster.

## Contents

| Folder | What it is |
|---|---|
| `report/` | The draft report (PDF and Word export of the Google Doc), 2.5% predicted tracking error. |
| `main-study/` | Code for every current result in the report (Dec 1–9 research round): EA, AMRW, MPM, Anchor; signal screen; junk-signal test; ridge fits. `make reproduce` rebuilds the tables; `make cluster` reruns everything (see its `Makefile`). |
| `main-study/data_prep/` | Data preparation: yearly `sf-quant` panels and assets (`prepare_history.py`) and CRSP recovery of missing returns (`recover_returns.py`). |
| `main-study/final/` | `report_series.csv.gz` (daily series of the 24 report strategies), `gdoc_perf.csv`, `gdoc_weights.csv`, `costs.csv`. |
| `earlier-studies/2026-10-27-alpha-pooling/` | October study: equal alpha vs ridge-weighted alpha pooling, five signals (Appendix E, row "Oct 2026"). |
| `earlier-studies/2026-11-27-signal-tilts/` | Train/test ridge vs equal weight, long-short and long-only, marginal tilts and TC effect (Appendix E, "Nov 27"; Barra-momentum TC example in the body). |
| `earlier-studies/2026-11-30-adaptive-combination/` | First AMRW study and the ridge / ridge + TC comparison (Appendix E, "Nov 30"; ridge + TC results in the body). |

## Where each part of the report comes from

| Report section | Code | Result files |
|---|---|---|
| Problem and setup (alpha recipe, constraints, timing, optimizer) | `main-study/data.py`, `optimizer.py`, `run.py` | – |
| Signal sets, Appendix A (screen) | `main-study/sigbuild.py`, `select_signals.py`, `config.py` (screen strategies `ls_*`) | `main-study/results/report/screen_results.csv` |
| Ridge regression (junk coefficient, ridge strength) | `main-study/regjunk.py`, `adaptive.py` (`ridge_strength`) | – (fits on Fulton: `results/junkreg_fits*.parquet`) |
| Ridge, ridge + TC results | `earlier-studies/2026-11-30-adaptive-combination/compare.py`; `earlier-studies/2026-11-27-signal-tilts/run.py`; `earlier-studies/2026-10-27-alpha-pooling/experiment.py` | `.../compare/test_period_comparison.csv`, `.../signal-tilts/results/base_portfolios.csv`, `constraint_effect.csv`, `marginal_tilts.csv`, `.../alpha-pooling/results/summary.csv` |
| AMRW (scores, update, timing) | `main-study/adaptive.py` (`score`, `update`, `ScoreQueue`), `run.py` (strategy loop) | – |
| MPM, Anchor (and MIR) | `main-study/run.py` (variants `mve`, `anchor`, `mir`), `config.py` (tasks 125–146) | – |
| Junk-signal test | `main-study/junk.py`, `junk_report_local.py` | `main-study/junk/junk_results.csv` and figures |
| Table 1, Appendices B–C (performance) | `main-study/gdoc_tables_local.py` (reproduces the report numbers exactly) | `main-study/final/gdoc_perf.csv` |
| Turnover, break-even cost, net IR | `main-study/cost_table_local.py` | `main-study/final/costs.csv` |
| Appendix D (signal-set comparison) | `main-study/final_report_local.py` | `main-study/final/all_results.csv` |
| Appendix F (weight shares) | `main-study/gdoc_tables_local.py` | `main-study/final/gdoc_weights.csv` |
| Appendix G (averaged scores for monthly AMRW) | `main-study/avg_report_local.py`; `config.py` tasks 147–158 (`avg`), `run.py` variant `avg` | `main-study/avg/avg_results.csv`, `avg_weights.csv` |
| Crisis-window and turnover caveats | `main-study/extra_stats.py` | `main-study/final/all_results.csv` |

## How the main study runs

1. `config.py` lists every strategy as a numbered task (`STRATEGIES`). Each has a signal set, rebalancing frequency, method (`kind`/`variant`) and parameters.
2. `submit.sh <stage>` submits a Slurm array of tasks via `run.sbatch`; `run.py port <task>` runs one backtest and writes `results/strategies/<name>/daily.parquet`.
3. `junk_export.py` collects the daily series into CSVs; the `*_local.py` scripts compute the tables and figures.
4. `fulton.sh` is the local helper that uploads code, submits a stage, waits and fetches results. Another user sets
   `FULTON_USER=<netid>` (and `SF_QUANT_SRC`, `SF_PYTHON` if the paths differ).
5. The `Makefile` runs the stages in the right order: `make cluster` (prep → base → bab → junk → ridge → signals →
   fixes → pm25 → export → tables).

Key conventions: long-only against the cap-weighted Russell 3000, zero predicted active beta, 2.5% predicted TE
(Barra), signal at close t, trade at close t+1, January 2000 to July 3, 2025, gross of costs. IR = annualized mean /
annualized std of daily active return. Differences are tested with Newey–West t-statistics (5 lags).
