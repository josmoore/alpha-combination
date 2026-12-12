# Signal tilts: train/test ridge vs equal weight, with marginal tilts

Signals: Barra momentum, Barra reversal, ivol (sf-quant scores).
Constraints: zero active investment, zero active beta, predicted TE <= 2.5%,
fully invested total portfolio; run long-short and long-only. Daily rebalancing,
signal at close t, trade at close t+1. No trading costs.

## Time split (by execution date)
| Period | Use |
|---|---|
| 2000-2004 | Ridge warm-up only (labels feed the first fits) |
| 2005-2014 | Training: 30-setting grid, pick best long-short IR |
| 2015-latest | Test: selected half-life/penalty frozen; coefficients keep refitting daily |

Ridge: exponentially weighted, zero prior, target = next-day market-beta residual
return, fitted only on returns known before each trade. Grid: half-lives 63, 126,
252, 504, 1260 sessions x penalties 0.5, 5, 18, 50, 75, 125.

Equal weight: alpha = z_barra_momentum + z_barra_reversal + z_ivol, where z is the
score after the same trailing (252-session) standardization the ridge uses.

## Marginal tilts
Signal weights m (equal: 1,1,1; ridge: that day's coefficients). Tilt toward
signal j: m_j += 1% x sum|m| (e.g. 1, .5, -.25 -> +0.0175; equal -> 1.03).
Re-optimize under the same constraints; tilt portfolio = tilted active weights
minus base active weights. Reported per tilt: annual tilt return (bp), tilt IR,
change in portfolio IR, change in long-only transfer coefficient.

Transfer coefficient (same definition as the 27 Oct Codex study):
TC = (alpha'h_LO / risk_LO) / (alpha'h_LS / risk_LS). Long-short TC = 1.

## Files
- `config.py` settings; `ridge.py` ridge math; `data.py` inputs; `optimizer.py` solver; `run.py` stages
- `test_ridge.py` numpy-only check of the ridge and tilt sizes (run locally)
- `run.sbatch`, `submit.sh` Slurm jobs (`./submit.sh pilot`, then `./submit.sh full`)

## Outputs (results/)
`grid_training_summary.csv`, `selection.json`, `base_portfolios.csv`,
`marginal_tilts.csv`, `constraint_effect.csv`, `daily_results.parquet`,
`coefficients.parquet`, and `figures/*.png`.

Data come from the prepared panels of the 18 Nov Black-Litterman run
(`~/q-bot/five-signal-split-20261118/black-litterman/prepared`).
