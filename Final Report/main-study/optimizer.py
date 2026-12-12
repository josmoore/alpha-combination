"""Max expected active return s.t. zero active investment, zero active beta,
predicted TE <= cap, and (long-only mandate) benchmark + active >= 0.

Same sparse second-order-cone formulation as the 18 Nov grid/BL code, built
once per day and mandate and re-solved for each alpha with solver.update.
Tolerances are tightened because tilts are small differences of two solves.
"""
import clarabel
import numpy as np
from scipy import sparse


class Problem:
    def __init__(self, e, f, s, b, beta, *, long_only, cap):
        n, k = e.shape
        self.n, self.k = n, k
        eig, vec = np.linalg.eigh(f)
        if eig.min() < -1e-10:
            raise ValueError("factor covariance not PSD")
        self.root = vec * np.sqrt(np.maximum(eig, 0))
        self.e, self.sqrt_s, self.beta, self.b, self.long_only, self.cap = e, np.sqrt(s), beta, b, long_only, cap
        size = n + k
        eq = np.vstack([np.ones(n), beta])
        A = [sparse.bmat([[sparse.csc_matrix(eq), sparse.csc_matrix((2, k))],
                          [-sparse.csc_matrix(e.T), sparse.eye(k)]]),
             sparse.csc_matrix((1, size)),
             sparse.bmat([[sparse.csc_matrix((k, n)), -sparse.csc_matrix(self.root.T)],
                          [-sparse.diags(self.sqrt_s), sparse.csc_matrix((n, k))]])]
        rhs = [np.zeros(2 + k), np.r_[cap, np.zeros(size)]]
        cones = [clarabel.ZeroConeT(2 + k), clarabel.SecondOrderConeT(1 + size)]
        if long_only:
            A.append(sparse.hstack([-sparse.eye(n), sparse.csc_matrix((n, k))]))
            rhs.append(b)
            cones.append(clarabel.NonnegativeConeT(n))
        st = clarabel.DefaultSettings()
        st.verbose = False
        st.max_threads = 1
        st.max_iter = 400
        st.tol_gap_abs = st.tol_gap_rel = 1e-10
        st.tol_feas = 1e-10
        self.solver = clarabel.DefaultSolver(sparse.csc_matrix((size, size)), np.zeros(size),
                                             sparse.vstack(A, format="csc"), np.concatenate(rhs), cones, st)

    def risk(self, w):
        return float(np.linalg.norm(np.r_[self.root.T @ (self.e.T @ w), self.sqrt_s * w]))

    def solve(self, alpha):
        """alpha is normalized by its max |value| (the objective is scale-free under a TE cap)."""
        a = alpha / max(float(np.abs(alpha).max()), 1e-20)
        self.solver.update(q=np.r_[-a, np.zeros(self.k)])
        res = self.solver.solve()
        if res.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
            raise ValueError(f"optimizer failed: {res.status}")
        w = np.asarray(res.x[:self.n])
        risk = self.risk(w)
        assert abs(w.sum()) < 1e-5 and abs(w @ self.beta) < 1e-5 and risk <= self.cap + 1e-6
        if self.long_only:
            assert (self.b + w).min() > -1e-6
        return w, risk, float(a @ w)
