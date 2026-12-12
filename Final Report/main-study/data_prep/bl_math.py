"""Low-rank Black--Litterman computations.

All returns and view uncertainties are DAILY DECIMAL quantities. Risk model
components supplied to posterior_forecast must also be daily decimal variance.
No implicit choice of prior strength, confidence scores, or sample dates.
"""
import numpy as np

SIGNALS = ('momentum', 'barra_momentum', 'reversal', 'barra_reversal', 'ivol')


def orthogonal_scores(raw):
    """Daily cross-sectional OLS with intercept, on finite paired observations.

    Barra momentum/reversal become residuals against their regular counterpart.
    Missing scores become zero AFTER residualization and standardization.
    """
    x = np.array(raw, dtype=float, copy=True)
    if x.ndim != 2 or x.shape[1] != 5:
        raise ValueError('Expected five signal columns in SIGNALS order')
    diagnostics = []
    for regular, barra in [(0, 1), (2, 3)]:
        mask = np.isfinite(x[:, regular]) & np.isfinite(x[:, barra])
        if mask.sum() < 20:
            raise ValueError('Insufficient observations for Barra residualization')
        design = np.column_stack([np.ones(mask.sum()), x[mask, regular]])
        if np.linalg.matrix_rank(design) < 2:
            raise ValueError('Regular signal has no cross-sectional variation')
        y = x[mask, barra].copy()
        intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y - design @ np.array([intercept, slope])
        x[:, barra] = np.nan
        x[mask, barra] = residual
        diagnostics.append(dict(signal=SIGNALS[barra], n=int(mask.sum()),
                                intercept=float(intercept), slope=float(slope),
                                before_corr=float(np.corrcoef(design[:, 1], y)[0, 1]),
                                after_corr=float(np.corrcoef(design[:, 1], residual)[0, 1])))
    missing = (~np.isfinite(x)).sum(axis=0)
    mean = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
    sd = np.nanstd(np.where(np.isfinite(x), x, np.nan), axis=0)
    if np.any(~np.isfinite(sd)) or np.any(sd < 1e-12):
        raise ValueError('Missing or constant signal')
    z = np.nan_to_num((x - mean) / sd, nan=0, posinf=0, neginf=0)
    return z, diagnostics, missing


def view_portfolios(z, beta):
    """Return five zero-investment, zero-beta portfolios, each gross 2.

    These portfolios DEFINE the views; they are not the final allocation.
    Their daily realized returns are the historical signal performance used
    for Q and Omega. Independent normalization keeps view units identifiable.
    """
    beta = np.asarray(beta, dtype=float)
    if not np.isfinite(beta).all():
        raise ValueError('Nonfinite beta')
    design = np.column_stack([np.ones(len(beta)), beta])
    neutral = z - design @ np.linalg.lstsq(design, z, rcond=None)[0]
    gross = np.abs(neutral).sum(axis=0)
    if np.any(gross < 1e-12):
        raise ValueError('Degenerate signal view')
    p = (neutral * (2 / gross)).T
    if np.max(np.abs(p.sum(axis=1))) > 1e-9 or np.max(np.abs(p @ beta)) > 1e-9:
        raise ValueError('View neutrality failed')
    return p


def mean_uncertainty(history, confidence, lags=None):
    """Expanding means and Newey--West uncertainty of those means.

    Omega = D (long_run_covariance / T) D, D_jj = 1/sqrt(c_j).
    Thus qualitative confidence c in (0,1] inflates estimated uncertainty;
    off-diagonal terms retain correlated signal performance. This mapping is
    a disclosed modeling judgment, not a probability of a signal being true.
    """
    y = np.asarray(history, dtype=float)
    c = np.asarray(confidence, dtype=float)
    if y.ndim != 2 or len(y) < 252 or y.shape[1] != 5 or not np.isfinite(y).all():
        raise ValueError('Need at least 252 complete historical daily observations')
    if c.shape != (5,) or np.any(c <= 0) or np.any(c > 1):
        raise ValueError('Five confidence values in (0,1] required')
    n = len(y)
    lags = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else int(lags)
    if not 0 <= lags < n:
        raise ValueError('Invalid HAC lags')
    q = y.mean(axis=0)
    e = y - q
    sample = e.T @ e / (n - 1)
    hac = e.T @ e / n
    for lag in range(1, lags + 1):
        cross = e[lag:].T @ e[:-lag] / n
        hac += (1 - lag / (lags + 1)) * (cross + cross.T)
    scale = max(float(np.diag(sample).max()), 1e-20)
    vals, vecs = np.linalg.eigh((hac + hac.T) / 2)
    hac = (vecs * np.maximum(vals, scale * 1e-10)) @ vecs.T
    omega = hac / n / np.sqrt(np.outer(c, c))
    return q, omega, sample, lags


def posterior_forecast(p, q, omega, exposures, factor_covariance,
                       specific_variance, *, tau, prior=None):
    """Standard BL stock posterior without constructing an N by N covariance.

    mu = pi + tau Sigma P' (tau P Sigma P' + Omega)^-1 (Q - P pi).
    Prior must be explicitly supplied. The low-rank calculations are O(N K^2)
    rather than an N-stock matrix inversion. Return view gains for attribution.
    """
    if prior is None:
        raise ValueError('Supply an explicit prior vector')
    if tau <= 0:
        raise ValueError('tau must be positive')
    e, f, s = map(np.asarray, (exposures, factor_covariance, specific_variance))
    prior = np.asarray(prior)
    if np.any(s <= 0):
        raise ValueError('Missing/zero specific risk must be resolved upstream')
    sigma_pt = e @ (f @ (e.T @ p.T)) + s[:, None] * p.T
    system = tau * (p @ sigma_pt) + omega
    gain = np.linalg.solve(system, q - p @ prior)
    return prior + tau * sigma_pt @ gain, gain
