"""Exponentially weighted ridge with a zero prior, fitted from daily moments.

Math (matches BOTQ combination.fit_daily_ridge with center=0):
  For each trading day i keep the moments of (x, y) over that day's stocks:
    n, sum x_j, sum y, sum x_j x_l, sum x_j y.
  A fit as of date t uses every day whose label (forward return) is known
  strictly before t. Day i gets weight 2^(-age_i / h), age = sessions back
  from the newest eligible day. Weighted means/covariances give
    beta = (R + penalty * I)^-1 (c / s)
  where s = signal std devs, R = signal correlation matrix, c = cov(x, y).
  The penalty pulls standardized coefficients toward 0 (the zero prior).
"""
import numpy as np


def pairs(k):
    return [(i, j) for i in range(k) for j in range(i, k)]


def moment_width(k):
    return 1 + k + 1 + len(pairs(k)) + k


def ew_prefix(moments, half_life):
    """S[k] = sum_{i<k} 2^{-(k-1-i)/h} m_i, so S[k] is the fit using the first k days."""
    lam = 2.0 ** (-1.0 / half_life)
    out = np.zeros((len(moments) + 1, moments.shape[1]))
    for i, m in enumerate(moments):
        out[i + 1] = lam * out[i] + m
    return out


def fit(s, k, penalty):
    """Return (coefficients, means, scales) from one weighted moment vector."""
    total = s[0]
    if total < 30:
        raise ValueError("fewer than 30 matured observations")
    p = pairs(k)
    mx = s[1:1 + k] / total
    my = s[1 + k] / total
    exx = s[2 + k:2 + k + len(p)] / total
    exy = s[2 + k + len(p):] / total
    cov = np.empty((k, k))
    for v, (i, j) in zip(exx, p):
        cov[i, j] = cov[j, i] = v - mx[i] * mx[j]
    cross = exy - mx * my
    scales = np.maximum(np.sqrt(np.maximum(np.diag(cov), 0)), 1e-12)
    gram = cov / np.outer(scales, scales)
    coef = np.linalg.solve(gram + penalty * np.eye(k), cross / scales)
    return coef, mx, scales


def standardize(scores, means, scales):
    """Trailing standardization; missing scores become neutral (0), as in BOTQ."""
    return np.nan_to_num((scores - means) / scales, nan=0.0, posinf=0.0, neginf=0.0)


def tilted_weights(base):
    """Base signal weights plus one tilt per signal: +1% of sum |weights| on that signal."""
    base = np.asarray(base, dtype=float)
    size = TILT_FRACTION * np.abs(base).sum()
    tilts = [base + size * np.eye(len(base))[j] for j in range(len(base))]
    return size, tilts


TILT_FRACTION = 0.01
