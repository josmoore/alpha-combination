"""Numpy-only check: moment-based EW ridge equals a direct row-level weighted ridge."""
import numpy as np
import ridge

rng = np.random.default_rng(7)
k, days = 3, 400
rows = [rng.integers(20, 40) for _ in range(days)]
X = [rng.normal(size=(n, k)) @ np.array([[1, .3, 0], [0, 1, .2], [0, 0, 1]]) + rng.normal(size=k) for n in rows]
Y = [x @ np.array([2e-4, -1e-4, 5e-5]) + rng.normal(size=len(x)) * 1e-2 for x in X]

moments = np.zeros((days, ridge.moment_width(k)))
for d, (x, y) in enumerate(zip(X, Y)):
    cols = [np.ones(len(y)), *x.T, y, *[x[:, i] * x[:, j] for i, j in ridge.pairs(k)], *[x[:, i] * y for i in range(k)]]
    moments[d] = np.column_stack(cols).sum(axis=0)

for h in (63, 252):
    S = ridge.ew_prefix(moments, h)
    for upto in (100, 399):
        for pen in (0.5, 50.0):
            coef, mx, sc = ridge.fit(S[upto], k, pen)
            # Direct: rows of the first `upto` days, weight by day age.
            w = np.concatenate([np.full(rows[d], 2.0 ** (-(upto - 1 - d) / h)) for d in range(upto)])
            x = np.vstack(X[:upto]); y = np.concatenate(Y[:upto])
            m = np.average(x, axis=0, weights=w); s = np.sqrt(np.average((x - m) ** 2, axis=0, weights=w))
            z = (x - m) / s; zc = z - np.average(z, axis=0, weights=w); yc = y - np.average(y, weights=w)
            g = (zc * w[:, None]).T @ zc / w.sum(); r = (zc * w[:, None]).T @ yc / w.sum()
            direct = np.linalg.solve(g + pen * np.eye(k), r)
            np.testing.assert_allclose(coef, direct, rtol=1e-9, atol=1e-15)
            np.testing.assert_allclose(mx, m, rtol=1e-10); np.testing.assert_allclose(sc, s, rtol=1e-10)

size, tilts = ridge.tilted_weights([1, .5, -.25])
assert abs(size - .0175) < 1e-15 and np.allclose(tilts[2], [1, .5, -.2325])
size, tilts = ridge.tilted_weights([1, 1, 1])
assert abs(size - .03) < 1e-15 and np.allclose(tilts[0], [1.03, 1, 1])
print("ridge and tilt checks passed")
