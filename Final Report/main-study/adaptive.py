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


def update(c_prev, g, eta, kappa, floor=True, prior=PRIOR):
    """c_t = max(0, c_{t-1} + eta*g - kappa*(c_{t-1} - 1)); with floor=False (signed AMRW, 2 Dec 2026) the
    max(0, .) is dropped so a coefficient can go negative. Returns (c_t, raw, floored mask)."""
    raw = c_prev + eta * g - kappa * (c_prev - prior)        # eta, kappa may be per-signal arrays
    if not floor:
        return raw.copy(), raw, np.zeros(len(raw), dtype=bool)
    return np.maximum(raw, 0.0), raw, raw < 0


def delta_of(c, min_total=0.0):
    """Tilt size sum|c| / 300; min_total keeps it from collapsing when c is near 0 (ridge variants, 7 Dec 2026)."""
    return float(max(np.abs(c).sum(), min_total) / PERTURB_DIVISOR)


def perturbations(c, floor=True, min_total=0.0):
    """For each signal j: (j, c_plus, c_minus or None). None => forward difference (only when floored and the
    down-tilt would cross zero; signed AMRW always uses central differences)."""
    d = delta_of(c, min_total)
    out = []
    for j in range(len(c)):
        plus, minus = c.copy(), c.copy()
        plus[j] += d
        minus[j] -= d
        out.append((j, plus, None if (floor and minus[j] < 0) else minus))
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


def ridge_strength(bz):
    """Scale-free ridge evidence per signal: s_j = bz_j / mean_k |bz_k| (standardized ridge coefficients).
    Returns ones when there is no usable fit."""
    bz = np.asarray(bz, float)
    m = np.abs(bz).mean() if bz.size else 0.0
    if not np.all(np.isfinite(bz)) or m <= 0:
        return np.ones(len(bz))
    return bz / m


def cap_project(c, cap):
    """Cap the weight shares w = c / sum(c) at cap (caps sum to >= 1) by water-filling and return c with the same
    total. Excess above a cap goes to signals below their cap in proportion to their weights, or, if none of those
    has weight, in proportion to the room under their caps."""
    c = np.asarray(c, float); cap = np.asarray(cap, float)
    tot = c.sum()
    if tot <= 0 or not np.all(np.isfinite(cap)) or cap.sum() <= 0:
        return c.copy()
    if cap.sum() < 1:                          # caps must leave room for shares summing to 1
        cap = cap / cap.sum()
    w = c / tot
    for _ in range(100):
        over = w > cap + 1e-15
        excess = float((w[over] - cap[over]).sum())
        w[over] = cap[over]
        if excess <= 1e-14:
            break
        free = w < cap - 1e-15
        if not free.any():
            break
        basis = np.where(free, w, 0.0)
        if basis.sum() <= 0:
            basis = np.where(free, cap - w, 0.0)
        w = w + excess * basis / basis.sum()
    return w * tot
