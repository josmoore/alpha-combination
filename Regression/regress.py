"""Pooled panel regression of excess return on alphas, fitted from per-period moments.

Per period p (one signal date for daily, one month-end for monthly) and stocks with all
predictors present:  m_p = [n, sum x_j, sum y, sum x_j x_l (j<=l), sum x_j y, sum y^2].
A fit as of decision t uses only periods whose label is realized by t, combined with
  roll : equal weights on the newest W eligible periods
  decay: weight 2^(-age/H), age = periods back from the newest eligible period
  expanding: equal weights on every eligible period
Weighted means/covariances (moments / total weight) give, in standardized-x units,
  beta_z = (R + lam I)^-1 cov(z, y),   R = correlation matrix of x,  z_j = (x_j - mean_j)/sd_j
lam = 0 is OLS. Raw-alpha multipliers b = beta_z / sd, intercept a = ybar - xbar'b,
so the prediction is yhat = a + x'b (identical to the OLS / ridge-on-standardized fit).
"""
import numpy as np


def pairs(k):
    return [(i, j) for i in range(k) for j in range(i, k)]


def width(k):
    return 1 + k + 1 + len(pairs(k)) + k + 1


def moments(x, y):
    """x: (n,k) complete rows, y: (n,). Returns one moment vector."""
    k = x.shape[1]
    p = pairs(k)
    return np.r_[len(y), x.sum(0), y.sum(), [x[:, i] @ x[:, j] for i, j in p], x.T @ y, y @ y]


def window_sums(m, eligible, kind, size):
    """m: (P, w) period moments in period order. eligible[t] = number of leading periods usable at t.
    Returns S (T, w) with the weighted sum of eligible periods for each t."""
    P, w = m.shape
    pref = np.vstack([np.zeros(w), np.cumsum(m, axis=0)])
    e = np.asarray(eligible)
    if kind == "expanding":
        return pref[e]
    if kind == "roll":
        return pref[e] - pref[np.maximum(e - size, 0)]
    if kind == "decay":
        lam = 2.0 ** (-1.0 / size)
        ew = np.zeros((P + 1, w))
        for i in range(P):
            ew[i + 1] = lam * ew[i] + m[i]
        return ew[e]
    raise ValueError(kind)


def stats(s, k):
    total = s[0]
    p = pairs(k)
    mx = s[1:1 + k] / total
    my = s[1 + k] / total
    exx = s[2 + k:2 + k + len(p)] / total
    exy = s[2 + k + len(p):2 + k + len(p) + k] / total
    cov = np.empty((k, k))
    for v, (i, j) in zip(exx, p):
        cov[i, j] = cov[j, i] = v - mx[i] * mx[j]
    cross = exy - mx * my
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    return mx, my, cov, cross, sd


def fit(s, k, lam):
    """Returns raw multipliers b, intercept a, standardized coefficients beta_z."""
    mx, my, cov, cross, sd = stats(s, k)
    corr = cov / np.outer(sd, sd)
    beta_z = np.linalg.solve(corr + lam * np.eye(k), cross / sd)
    b = beta_z / sd
    return b, float(my - mx @ b), beta_z


def choose_lambda(s, k, target=0.5):
    """Penalty with ||beta_z(lam)|| = target * ||beta_z(0)|| (bisection in log lam)."""
    base = np.linalg.norm(fit(s, k, 0.0)[2])
    lo, hi = 1e-8, 1e8
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if np.linalg.norm(fit(s, k, mid)[2]) > target * base:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def average_ranks(a):
    """Ranks 1..n with tied values sharing the average of their positions (scipy.stats.rankdata 'average')."""
    a = np.asarray(a, dtype=float)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    return (upper - (cnt - 1) / 2.0)[inv.ravel()]


def spearman(a, b):
    """Spearman rank correlation with average ranks for ties; NaN if either input is constant."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(average_ranks(a), average_ranks(b))[0, 1])
