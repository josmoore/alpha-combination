"""Local checks of the regression math (synthetic data, no Fulton access)."""
import numpy as np
import regress as R

rng = np.random.default_rng(0)
k = 3
P = 40
xs, ys, ms = [], [], []
for p in range(P):
    n = rng.integers(50, 80)
    x = rng.normal(size=(n, k)) * [1, 2, 0.5] + [0.1, -0.2, 0.3]
    y = 0.01 + x @ [0.02, -0.01, 0.03] + rng.normal(scale=0.2, size=n)
    xs.append(x); ys.append(y); ms.append(R.moments(x, y))
m = np.array(ms)

# 1. expanding OLS == numpy least squares with intercept on the pooled eligible rows
e = [30]
S = R.window_sums(m, e, "expanding", None)[0]
b, a, _ = R.fit(S, k, 0.0)
X = np.vstack(xs[:30]); Y = np.concatenate(ys[:30])
coef = np.linalg.lstsq(np.c_[np.ones(len(Y)), X], Y, rcond=None)[0]
assert np.allclose(coef[1:], b) and np.isclose(coef[0], a), (coef, a, b)

# 2. rolling window == OLS on the last 10 eligible periods
S = R.window_sums(m, [30], "roll", 10)[0]
b, a, _ = R.fit(S, k, 0.0)
X = np.vstack(xs[20:30]); Y = np.concatenate(ys[20:30])
coef = np.linalg.lstsq(np.c_[np.ones(len(Y)), X], Y, rcond=None)[0]
assert np.allclose(coef[1:], b) and np.isclose(coef[0], a)

# 3. decay == weighted least squares with weights 2^(-age/H)
H = 7.0
S = R.window_sums(m, [30], "decay", H)[0]
b, a, _ = R.fit(S, k, 0.0)
w = np.concatenate([np.full(len(ys[p]), 2.0 ** (-(29 - p) / H)) for p in range(30)])
X = np.vstack(xs[:30]); Y = np.concatenate(ys[:30]); sw = np.sqrt(w)
coef = np.linalg.lstsq(np.c_[sw, X * sw[:, None]], Y * sw, rcond=None)[0]
assert np.allclose(coef[1:], b) and np.isclose(coef[0], a)

# 4. ridge on standardized x (weighted, per-observation scale) matches closed form
lam = 0.3
b, a, bz = R.fit(S, k, lam)
xm = (w @ X) / w.sum(); sd = np.sqrt((w @ (X - xm) ** 2) / w.sum())
Z = (X - xm) / sd; ym = (w @ Y) / w.sum()
lhs = (Z.T * w) @ Z / w.sum() + lam * np.eye(k)
rhs = (Z.T * w) @ (Y - ym) / w.sum()
assert np.allclose(np.linalg.solve(lhs, rhs), bz)
assert np.allclose(bz / sd, b)

# 5. penalty choice halves the standardized norm; ridge shrinks toward 0
lam = R.choose_lambda(S, k, 0.5)
assert np.isclose(np.linalg.norm(R.fit(S, k, lam)[2]), 0.5 * np.linalg.norm(R.fit(S, k, 0)[2]), rtol=1e-6)
print("lambda for 50% shrink:", round(lam, 4))

# 6. eligibility is respected: future periods never change a fit
S1 = R.window_sums(m, [20], "decay", H)[0]
m2 = m.copy(); m2[20:] *= 5
S2 = R.window_sums(m2, [20], "decay", H)[0]
assert np.allclose(S1, S2)

# 7. spearman: average ranks for ties, row-order invariant, NaN for a constant input
import pandas as pd
assert np.isclose(R.spearman(np.array([1, 2, 3.]), np.array([10, 30, 20.])), 0.5)
a = np.array([1.0, 1.0, 2.0, 3.0]); b = np.array([1.0, 2.0, 3.0, 4.0])
ref = pd.Series(a).rank().corr(pd.Series(b).rank())
for perm in ([0, 1, 2, 3], [1, 0, 2, 3], [3, 2, 1, 0]):
    assert np.isclose(R.spearman(a[perm], b[perm]), ref), (perm, R.spearman(a[perm], b[perm]), ref)
assert np.isclose(ref, 0.9486832980505138)
assert np.isnan(R.spearman(np.ones(4), b))
x = rng.normal(size=500).round(1); y = rng.normal(size=500).round(1)          # many ties
assert np.isclose(R.spearman(x, y), pd.Series(x).rank().corr(pd.Series(y).rank()))
assert np.array_equal(R.average_ranks([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
print("regression math checks passed")
