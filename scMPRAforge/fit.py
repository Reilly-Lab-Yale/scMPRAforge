"""
Maximum-likelihood negative binomial (NB) and zero-inflated NB (ZINB) regression for any design matrix.

    y ~ NB(mean mu, variance mu + mu^2 / theta),  log mu = X beta
    ZINB: y is 0 with probability pi, else NB,    logit pi = Z gamma

Columns of X and Z may be categorical or continuous, dense or sparse. Rows with the same (x, z, y) are merged into
one weighted row before fitting, which leaves the likelihood unchanged, so categorical designs cost no more than
their number of distinct rows.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln

LOG_THETA_BOUNDS = (-12.0, 12.0)  # at the upper bound the NB is a Poisson for any practical mean
CONVERGED_SCORE = 1e-2  # largest gradient of a converged fit, with each parameter in units of its standard error


@dataclass(frozen=True)
class Fit:
    beta: np.ndarray
    gamma: np.ndarray  # empty for NB
    theta: float
    loglik: float
    max_score: float  # largest scaled gradient at the solution, ignoring a theta held at its bound
    n_rows: int  # distinct rows after merging

    @property
    def converged(self):
        return self.max_score < CONVERGED_SCORE

    @property
    def aic(self):
        return 2 * (len(self.beta) + len(self.gamma) + 1) - 2 * self.loglik


def merge_rows(X, Z, y, w):
    """Merge identical (x, z, y) rows, summing weights. Candidates come from a random projection and are then checked."""
    rng = np.random.default_rng(0)
    h = X @ rng.standard_normal(X.shape[1]) + Z @ rng.standard_normal(Z.shape[1])
    order = np.lexsort((y, h))
    new = np.r_[True, (np.diff(h[order]) != 0) | (np.diff(y[order]) != 0)]
    group = np.empty(len(y), np.int64)
    group[order] = np.cumsum(new) - 1
    first = order[new]
    assert abs(X[first][group] - X).sum() == 0 and abs(Z[first][group] - Z).sum() == 0, "merged rows that differ"
    merged = np.bincount(group, weights=w)
    assert np.isclose(merged.sum(), w.sum()), f"merging changed the total weight: {w.sum()} -> {merged.sum()}"
    return X[first], Z[first], y[first], merged


def _negative_loglik(par, X, Z, y, w, zinb):
    """Value and gradient. par is beta, gamma (ZINB only), log theta."""
    p = X.shape[1]
    eta = np.clip(X @ par[:p], -50, 50)
    mu, theta = np.exp(eta), np.exp(par[-1])
    total = theta + mu
    # log(theta / total) loses all precision once theta >> mu
    log_p0 = -np.log1p(mu / theta)
    ll = gammaln(y + theta) - gammaln(theta) - gammaln(y + 1) + theta * log_p0 + y * (eta - np.log(total))
    d_eta = theta * (y - mu) / total
    d_theta = digamma(y + theta) - digamma(theta) + log_p0 + (mu - y) / total
    d_gamma = np.empty(0)
    if zinb:
        zero, g = y == 0, Z @ par[p:-1]
        from_nb = np.where(zero, expit(ll - g), 1.0)  # probability that the row is not an inflated zero
        ll = np.where(zero, np.logaddexp(g, ll), ll) - np.logaddexp(0, g)
        d_eta, d_theta = d_eta * from_nb, d_theta * from_nb
        d_gamma = Z.T @ (w * ((1 - from_nb) - expit(g)))
    return -(w @ ll), -np.r_[X.T @ (w * d_eta), d_gamma, (w @ d_theta) * theta]


def _solve(start, scale, args):
    """Minimize with every parameter in units of roughly its own standard error."""
    def scaled(u):
        value, gradient = _negative_loglik(u / scale, *args)
        return value, gradient / scale
    bounds = [(None, None)] * (len(start) - 1) + [tuple(b * scale[-1] for b in LOG_THETA_BOUNDS)]
    u = start * scale
    for _ in range(5):  # a restart clears the optimizer's memory of curvature
        s = minimize(scaled, u, jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=5000, maxfun=20000, maxcor=30, ftol=1e-15, gtol=1e-4))
        u, score = s.x, np.abs(s.jac)
        if u[-1] in bounds[-1]:
            score = score[:-1]
        if score.max() < CONVERGED_SCORE:
            break
    return u / scale, -s.fun, float(score.max())


def fit(X, y, Z=None, w=None, zinb=False):
    """
    Fit NB, or ZINB if zinb. Z defaults to an intercept. w holds the number of observations each row stands for.
    """
    y = np.asarray(y, float)
    X = sp.csr_matrix(X, dtype=float)
    if Z is not None and not zinb:
        raise ValueError("Z is the zero-inflation design; it needs zinb=True")
    Z = sp.csr_matrix(np.ones((len(y), 1))) if Z is None else sp.csr_matrix(Z, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    if not len(y) == X.shape[0] == Z.shape[0] == len(w):
        raise ValueError(f"rows differ: y {len(y)}, X {X.shape[0]}, Z {Z.shape[0]}, w {len(w)}")
    if not (np.isfinite(y).all() and (y >= 0).all() and (y == np.round(y)).all()):
        raise ValueError("y must be counts")
    if not (np.isfinite(w).all() and (w >= 0).all()):
        raise ValueError("w must be non-negative")
    if not (np.isfinite(X.data).all() and np.isfinite(Z.data).all()):
        raise ValueError("design matrices must be finite")
    if w @ y == 0:
        raise ValueError("every count is zero, so the mean cannot be estimated")
    X, Z, y, w = merge_rows(X, Z, y, w)

    log_mean = np.log((w @ y) / w.sum())
    scale_beta = np.sqrt(X.multiply(X).T @ (w * min(1.0, np.exp(log_mean)))) + 1e-8
    scale_theta = np.sqrt(w[y > 0].sum()) + 1e-8
    flat = np.linalg.lstsq((X.T @ X.multiply(w[:, None])).toarray(), X.T @ (w * log_mean), rcond=None)[0]
    par, loglik, score = _solve(np.r_[flat, 0.0], np.r_[scale_beta, scale_theta], (X, Z, y, w, False))
    if not zinb:
        return Fit(par[:-1], np.empty(0), float(np.exp(par[-1])), loglik, score, len(y))

    p, q = X.shape[1], Z.shape[1]
    scale_gamma = np.sqrt(Z.multiply(Z).T @ w) / 2 + 1e-8
    # the ZINB likelihood can have several maxima: start near the NB solution and from half the zeros inflated
    fits = [_solve(np.r_[par[:-1], np.full(q, g), par[-1]], np.r_[scale_beta, scale_gamma, scale_theta], (X, Z, y, w, True))
            for g in (-4.0, 0.0)]
    par, loglik, score = max(fits, key=lambda s: s[1])
    return Fit(par[:p], par[p:-1], float(np.exp(par[-1])), loglik, score, len(y))
