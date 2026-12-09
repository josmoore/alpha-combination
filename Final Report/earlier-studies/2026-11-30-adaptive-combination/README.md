# Adaptive signal combination by realized marginal portfolio performance

Signals: Barra momentum, Barra reversal, ivol. Inputs: sf-quant predicted alphas (`load_alphas`, `alpha_value`).
Every portfolio: zero active investment, zero active beta, long-only total weights, fully invested,
predicted TE <= 2.5% (changed from 5% at user request). Same optimizer, risk model and universe as the earlier runs. **Gross** results:
the existing backtest conventions have no cost model; turnover is reported (net = gross).

## Conventions (reused)
- Universe/benchmark: dated sf-quant Russell 3000 (`in_universe`), execution-date cap weights.
- Timing: alphas/beta/risk at close of signal date sd_t; trade at close ex_t = sd_t + 1 session;
  earn the return to close rd_t = ex_t + 1 session.
- Missing alpha -> 0 for that signal. Names without lagged beta/specific risk stay at benchmark weight.
- Missing returns: CRSP recovery, else 0%. Days without consecutive sessions or risk data are skipped.
- Optimizer scales each combined alpha by its max |value| (unchanged).

## Timing of learning (decided with the user)
A portfolio formed at ex_t has its outcome at close rd_t = signal date of decision t+2. The update
at decision t uses the newest completed, unused score: normally the one formed at decision t-2.
Each score is used once. If several become available at once (after a gap), only the newest is used.

## Rule
delta = sum|c|/300; c+/- = c +/- delta on one signal; forward difference if c - delta < 0.
g = (r+ - r-)/(2 delta) or (r+ - r0)/delta, decimal active returns.
V1: c = max(0, c + eta g). V2: c = max(0, c + eta g - kappa (c - 1)), kappa = 1 - 2^(-1/H).
Grid: eta 1, 10, 100; H = inf (V1), 21, 63, 126, 252. Constant strategy: c = [1,1,1].
Units: c multiplies alpha_value; g is decimal daily active return per unit coefficient.

## Periods
Selection: first 2005 trading date .. 2015-06-30 (best gross active IR within V1, within V2, overall).
Test: 2015-07-01 .. last reliable date (from the data audit in `results/endpoint.json`).
No reset at the split: each strategy runs as one continuous history.

## Run (Mac Terminal, this folder)
`./fulton.sh login`, then `./fulton.sh pilot`, then `./fulton.sh full`.
Local check: `python3 test_adaptive.py` (update rule, perturbations, timing, half-life).

## Data audit result (pilot, 30 Nov)
Last reliable date: **2025-07-03**. From 2025-07-07 the sf-quant alphas, Barra exposures and
covariance are all missing. Isolated issue: 2008-12-24 to 2008-12-30, where Barra momentum alpha
covers only ~3% of the universe. Those 4 days are traded with missing alphas treated as 0 (the
existing convention), so the momentum perturbation has almost no effect on them.
