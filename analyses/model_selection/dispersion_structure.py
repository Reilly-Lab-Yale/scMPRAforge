#!/usr/bin/env python
"""How should NB dispersion be shared across CREs for simulation?

The simulator draws every count from NB(mu, theta) with a single theta per
dataset: the mean of the per-model fitted thetas (Bounds.theta). This asks
whether that is adequate, against a mean-dispersion trend per cell type
(DESeq2/edgeR style) and per-(CRE, cell type) dispersions.

Per (CRE, cell type) group of (MPRA barcode, cell) observations:
  Lalanne et al. (zeros recorded): NB, mu = group mean (its MLE for any
      dispersion), alpha = 1/theta by profile likelihood.
  Zhao et al., Yin et al. (nonzero counts only): zero-truncated NB, mu and
      alpha jointly.
Then, per dataset:
  trend   lowess of log alpha on log mu over groups (alpha floored at 1e-4,
          the Poisson end);
  scatter SD of log alpha around the trend, against the SD obtained by
          simulating every group from the trend at its own mu and n and
          re-estimating -- the scatter sampling alone produces;
  fit     log-likelihood per observation under the simulator's single theta,
          a dataset-wide MLE alpha, the trend, and per-group alpha.
Groups need MIN_OBS observations and MIN_GT1 counts above 1.

    python dispersion_structure.py <dataset> <table> [--sim-theta T]
        -> dispersion_structure_<dataset>.tsv
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from scipy import optimize, special
from statsmodels.nonparametric.smoothers_lowess import lowess

HERE = pathlib.Path(__file__).resolve().parent
MIN_OBS, MIN_GT1 = 50, 5
A_LO, A_HI = 1e-4, 1e3
N_NULL = 3
SEED = 20261221


def nb_logpmf(y, mu, a):
    r = 1.0 / a
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def nb_p0(mu, a):
    return (1.0 + a * mu) ** (-1.0 / a)


def ll(vals, cnts, mu, a, truncated):
    lp = nb_logpmf(vals, mu, a)
    if truncated:
        lp = lp - np.log1p(-nb_p0(mu, a))
    return float(np.sum(cnts * lp))


def fit_group(vals, cnts, truncated):
    """(mu, alpha) MLE for one group, from its count histogram."""
    if not truncated:
        mu = float(np.sum(vals * cnts) / cnts.sum())
        f = lambda la: -ll(vals, cnts, mu, np.exp(la), False)
        la = optimize.minimize_scalar(f, bounds=(np.log(A_LO), np.log(A_HI)), method="bounded").x
        return mu, float(np.exp(la))
    m = float(np.sum(vals * cnts) / cnts.sum())
    f = lambda p: -ll(vals, cnts, np.exp(p[0]), np.exp(np.clip(p[1], np.log(A_LO), np.log(A_HI))), True)
    best = None
    for la0 in (np.log(0.05), np.log(1.0)):
        r = optimize.minimize(f, x0=[np.log(max(m - 0.9, 0.05)), la0], method="Nelder-Mead",
                              options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    return float(np.exp(best.x[0])), float(np.exp(np.clip(best.x[1], np.log(A_LO), np.log(A_HI))))


def draw(mu, a, n, truncated, rng):
    r = 1.0 / a
    if not truncated:
        return rng.negative_binomial(r, r / (r + mu), size=n)
    out = np.empty(0, dtype=int)
    while out.size < n:
        x = rng.negative_binomial(r, r / (r + mu), size=2 * n + 100)
        out = np.concatenate([out, x[x > 0]])
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["shendure", "cohen", "seelig"])
    ap.add_argument("table", type=pathlib.Path)
    ap.add_argument("--sim-theta", type=float, required=True, help="Bounds.theta the simulator uses")
    a = ap.parse_args()
    truncated = a.dataset != "shendure"

    d = pd.read_csv(a.table, sep="\t", usecols=["cre_id", "cell_type", "umis_mpra_bc"])
    y = pd.to_numeric(d.umis_mpra_bc, errors="raise").astype(int)
    assert (y >= 0).all()
    if truncated:
        assert (y > 0).all(), f"{a.dataset}: expected nonzero counts only"
    d = d.assign(y=y)
    hist = d.groupby(["cell_type", "cre_id", "y"], observed=True).size().rename("n").reset_index()

    rows, groups = [], {}
    for (ct, cre), h in hist.groupby(["cell_type", "cre_id"], observed=True):
        vals, cnts = h.y.to_numpy(float), h.n.to_numpy(float)
        if cnts.sum() < MIN_OBS or cnts[vals > 1].sum() < MIN_GT1:
            continue
        mu, al = fit_group(vals, cnts, truncated)
        groups[(ct, cre)] = (vals, cnts)
        rows.append({"cell_type": ct, "cre_id": cre, "n": int(cnts.sum()), "mean_obs": float(np.sum(vals * cnts) / cnts.sum()),
                     "mu": mu, "alpha": al})
    g = pd.DataFrame(rows)
    assert len(g) >= 20, f"only {len(g)} groups pass the filters"
    lm, la = np.log(g.mu.to_numpy()), np.log(g.alpha.to_numpy())
    g["trend_log_alpha"] = lowess(la, lm, frac=0.5, return_sorted=False)
    resid_sd = float(np.std(la - g.trend_log_alpha))

    # scatter that sampling alone produces around the trend
    rng = np.random.default_rng(SEED)
    null_sd = []
    for _ in range(N_NULL):
        la_null = []
        for row in g.itertuples():
            x = draw(row.mu, float(np.exp(row.trend_log_alpha)), row.n, truncated, rng)
            v, c = np.unique(x, return_counts=True)
            la_null.append(np.log(fit_group(v.astype(float), c.astype(float), truncated)[1]))
        la_null = np.array(la_null)
        null_sd.append(float(np.std(la_null - lowess(la_null, lm, frac=0.5, return_sorted=False))))

    # log-likelihood per observation under each sharing scheme
    def total(alpha_of):
        return sum(ll(*groups[(r.cell_type, r.cre_id)], r.mu, alpha_of(r), truncated) for r in g.itertuples())
    n_obs = g.n.sum()
    a_sim = 1.0 / a.sim_theta
    common = optimize.minimize_scalar(lambda q: -total(lambda r: np.exp(q)), bounds=(np.log(A_LO), np.log(A_HI)),
                                      method="bounded").x
    fits = {"simulator theta": total(lambda r: a_sim),
            "one alpha (MLE)": total(lambda r: np.exp(common)),
            "trend": total(lambda r: np.exp(r.trend_log_alpha)),
            "per group": total(lambda r: r.alpha)}

    g.to_csv(HERE / f"dispersion_structure_{a.dataset}.tsv", sep="\t", index=False)
    q = g.mu.quantile([0.1, 0.5, 0.9]).to_numpy()
    tr = np.interp(np.log(q), np.sort(lm), g.trend_log_alpha.to_numpy()[np.argsort(lm)])
    print(f"{a.dataset}: {len(g)} groups, {int(n_obs):,} observations, "
          f"{'zero-truncated NB' if truncated else 'NB'}")
    print(f"  simulator theta {a.sim_theta:g} (alpha {a_sim:.4g}); dataset MLE alpha {np.exp(common):.4g}")
    print(f"  per-group alpha: median {g.alpha.median():.4g}, 10th {g.alpha.quantile(.1):.4g}, 90th {g.alpha.quantile(.9):.4g}")
    print("  trend alpha at mu 10th/50th/90th pct (" + ", ".join(f"{v:.3g}" for v in q) + "): "
          + ", ".join(f"{np.exp(t):.4g}" for t in tr))
    print(f"  SD of log alpha around trend: {resid_sd:.3f}   (sampling alone: {np.mean(null_sd):.3f})")
    base = fits["simulator theta"]
    for k, v in fits.items():
        print(f"  loglik/obs {k:16s} {v / n_obs:+.5f}   (vs simulator theta {(v - base) / n_obs:+.5f})")


if __name__ == "__main__":
    main()
