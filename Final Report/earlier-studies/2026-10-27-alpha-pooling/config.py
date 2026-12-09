"""Fixed research choices for the five-signal portfolio experiment.

Change this file before the first production run, then retain a copy with results.
Dates and priors are explicit so that a reviewer can reproduce every decision.
"""

from datetime import date
import os

SIGNALS = ("ivol", "momentum", "barra_momentum", "reversal", "barra_reversal")
# Display names only. Keep stable strategy keys in CSV files for reproducibility.
METHOD_NAMES = {
    "control_1": "Equal Portfolios",
    "control_2": "Equal-Signal Alpha Pooling",
    "method_2": "Ridge-Weighted Alpha Pooling",
}
DATA_START = date(2000, 1, 1)
TRAIN_END = date(2016, 6, 30)
TEST_START = date(2016, 7, 1)
# The default remains the requested end date. A dated, separate partial run
# can override it when the production tables have a documented coverage gap.
TEST_END = date.fromisoformat(os.environ.get("ALPHA_TEST_END", "2026-06-30"))
TARGET_TE = 0.025
TRADING_DAYS = 252

# A coefficient of one means that the existing signal alpha is taken at face
# value.  These are explicit neutral economic priors, pending team input.
RIDGE_PRIOR = (1.0, 1.0, 1.0, 1.0, 1.0)

# Penalty = RIDGE_FRACTION * trace(X'X) / number_of_signals.  This scales with
# the expanding sample and gives the prior a stable relative influence.
RIDGE_FRACTION = 0.1

# These are the only two mandate variations.  The reference retains dollar
# and beta neutrality and the same risk cap, but removes total long-only.
MANDATE = ("ZeroInvestment", "ZeroBeta", "LongOnly")
REFERENCE = ("ZeroInvestment", "ZeroBeta")
