"""Pure functions for the adaptive coefficient rule (no data access; unit-tested locally).

Units: coefficients c are dimensionless multipliers on sf-quant alpha_value.
A score g is a decimal daily active return per unit of coefficient, e.g.
g = 1e-3 means raising that coefficient by 1 adds 0.1% of active return that day.
An update moves c by eta * g, so eta = 100 and g = 1e-3 move c by 0.1.
"""
import math

import numpy as np

from config import PERTURB_DIVISOR, PRIOR


def kappa_from_half_life(h):
    """Pull toward the prior with half-life h updates; Version 1 (h = inf) has kappa = 0."""
    if h is None or math.isinf(h):
        return 0.0
    return 1.0 - 2.0 ** (-1.0 / h)


def update(c_prev, g, eta, kappa):
    """c_t = max(0, c_{t-1} + eta*g - kappa*(c_{t-1} - 1)). Returns (c_t, raw, floored mask)."""
    raw = c_prev + eta * g - kappa * (c_prev - PRIOR)
    return np.maximum(raw, 0.0), raw, raw < 0


def delta_of(c):
    return float(np.abs(c).sum() / PERTURB_DIVISOR)


def perturbations(c):
    """For each signal j: (j, c_plus, c_minus or None). None => forward difference."""
    d = delta_of(c)
    out = []
    for j in range(len(c)):
        plus, minus = c.copy(), c.copy()
        plus[j] += d
        minus[j] -= d
        out.append((j, plus, None if minus[j] < 0 else minus))
    return d, out


def score(r_plus, r_minus, r_base, d, forward):
    """Central: (r+ - r-)/(2d). Forward: (r+ - r0)/d. Decimal returns. d = 0 -> neutral 0."""
    if d == 0:
        return 0.0
    return (r_plus - r_base) / d if forward else (r_plus - r_minus) / (2.0 * d)


class ScoreQueue:
    """Completed scores keyed by formation index s, usable once their outcome date has passed.

    take(signal_date) returns the most recent score with availability <= signal_date that is
    newer than the last one used. Older unused scores are never used later (no reuse, no
    backfilling): with ordinary consecutive sessions this is the score formed two decision
    dates earlier.
    """

    def __init__(self):
        self.items = {}
        self.last_used = -1

    def add(self, s, available, g):
        self.items[s] = (available, g)

    def take(self, signal_date):
        ready = [s for s, (a, _) in self.items.items() if s > self.last_used and a <= signal_date]
        if not ready:
            return None
        s = max(ready)
        self.last_used = s
        avail, g = self.items[s]
        for k in [k for k in self.items if k <= s]:
            del self.items[k]
        return s, avail, g
