"""Numpy-only checks of the update rule, perturbations, scores and score timing."""
from datetime import date

import numpy as np

import adaptive as A

# Half-life check: zero scores, no floor -> deviation from 1 halves after H updates.
for H in (21, 63, 126, 252):
    k = A.kappa_from_half_life(H)
    c = np.array([3.0, 0.2, 1.5])
    for _ in range(H):
        c, _, fl = A.update(c, np.zeros(3), eta=10.0, kappa=k)
        assert not fl.any()
    np.testing.assert_allclose(c - 1, np.array([2.0, -0.8, 0.5]) / 2, rtol=1e-12)
assert A.kappa_from_half_life(float("inf")) == 0.0

# Version 1 with zero score stays put; floor at zero; Version 1 cannot reactivate from 0 with g=0.
c, raw, fl = A.update(np.array([0.0, 1.0, 2.0]), np.array([0.0, -0.05, 0.0]), eta=100.0, kappa=0.0)
assert np.allclose(c, [0, 0, 2]) and fl.tolist() == [False, True, False] and raw[1] == -4.0
# Version 2 reactivates from 0 through the pull.
c, _, _ = A.update(np.array([0.0, 1.0, 1.0]), np.zeros(3), eta=1.0, kappa=A.kappa_from_half_life(21))
assert c[0] > 0

# Perturbation size and forward-difference rule.
d, p = A.perturbations(np.array([1.0, 1.0, 1.0]))
assert abs(d - 0.01) < 1e-15 and all(m is not None for _, _, m in p)
d, p = A.perturbations(np.array([0.005, 1.0, 2.0]))
assert abs(d - 3.005 / 300) < 1e-15 and p[0][2] is None and p[1][2] is not None
assert A.score(2e-4, 0.0, 1e-4, 0.01, True) == (2e-4 - 1e-4) / 0.01
assert A.score(2e-4, -2e-4, 0.0, 0.01, False) == 4e-4 / 0.02
assert A.score(1.0, 1.0, 1.0, 0.0, False) == 0.0

# Timing: decision t uses the score from t-2 (outcome at close t-1 = signal date of t); each once.
q = A.ScoreQueue()
sessions = [date(2005, 1, d) for d in (3, 4, 5, 6, 7, 10, 11)]
used = []
for t in range(1, len(sessions) - 2):
    sd_t, ex_t = sessions[t - 1], sessions[t]
    got = q.take(sd_t)
    if got:
        used.append((t, got[0]))
        assert got[1] <= sd_t < ex_t
    q.add(t, sessions[t + 1], 0.0)       # portfolio formed at ex_t, outcome at close t+1
assert used == [(t, t - 2) for t in range(3, len(sessions) - 2)], used
assert len({s for _, s in used}) == len(used)
print("adaptive rule checks passed (incl. half-life check)")
