#!/usr/bin/env python
"""Overdispersion of scMPRA counts under a zero-truncated Poisson, all datasets.

overdispersion.py measures the Pearson dispersion of an untruncated Poisson
and can therefore only use Lalanne et al., the one published table that
records its zero counts. Zhao et al. and Yin et al. list nonzero counts only,
so an untruncated model fitted to them conditions on detection and reports
apparent underdispersion. This script asks the same question of all three
datasets on the same footing: the nonzero counts, under a zero-truncated
Poisson (ZTP). Lalanne et al. is restricted to its nonzero rows here so that
every dataset is treated identically.

The design matches overdispersion.py: for each cell type, one model with CRE
identity as a categorical predictor,

    mpra_umis | mpra_umis > 0 ~ ZTP(lambda_cre),    one lambda per CRE.

With a categorical predictor and no other covariate the maximum-likelihood fit
is separable: each (cell type, CRE) group's lambda solves
lambda / (1 - exp(-lambda)) = mean of that group's counts. No GLM optimiser is
needed, which is what makes Yin et al.'s 1,343 CREs and Zhao et al.'s 3.2M
rows tractable (statsmodels' truncated models also silently ignore
freq_weights, so the tables cannot be collapsed to (CRE, count) weights).

Statistic: the Pearson dispersion phi = X2 / (n - p), with ZTP mean
mu = lambda / (1 - exp(-lambda)) and variance mu (1 + lambda - mu); p is the
number of groups. phi is 1 when the counts are ZTP about the fitted means.
Its null is simulated: draw ZTP counts at the fitted lambdas, refit every
group, recompute phi.

Only groups with at least MIN_GT1 counts above 1 are used, in the data and in
every simulation. A group of nearly all 1s carries almost no information about
its variance: its X2 is about n - 1 if it holds a single count above 1 and 0
if it holds none, so phi over such groups mostly counts how many are not all
1s. The simulated null cannot reproduce that, because a group that is all 1s
in the data fits lambda = 0 and stays all 1s in every draw, and the null then
runs low -- by 4% with about 5 counts above 1 per group and by 30-45% with
about 1 (true ZTP data, 200 groups). From about 20 counts above 1 per group
data and null agree to within 0.3%. The groups used are fixed from the data,
so the null scores exactly the groups the data does.

    python overdispersion_truncated.py [--datasets shendure cohen seelig]
        -> overdispersion_truncated.tsv
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

from overdispersion import MIN_CRES, MIN_ROWS, TABLES, TRUNCATED_TABLES, read_counts

HERE = pathlib.Path(__file__).resolve().parent
MIN_GT1 = 20     # counts above 1 a group needs to inform its variance (see top)
ALL_TABLES = {**TABLES, **TRUNCATED_TABLES}


def ztp_mean(lam):
    """E[y | y > 0] for Poisson(lam); 1 at lam = 0."""
    lam = np.asarray(lam, dtype=float)
    out = np.ones_like(lam)
    pos = lam > 0
    out[pos] = lam[pos] / -np.expm1(-lam[pos])
    return out


def ztp_var(lam):
    """Var[y | y > 0] for Poisson(lam) = mu (1 + lam - mu); 0 at lam = 0."""
    mu = ztp_mean(lam)
    return mu * (1.0 + np.asarray(lam, dtype=float) - mu)


def fit_lambda(m):
    """Solve ztp_mean(lam) = m for each group mean m >= 1, by bisection.

    ztp_mean is increasing from 1 at lam = 0, and ztp_mean(lam) > lam, so the
    root lies in [0, m]. 100 halvings of an interval of width m <= 1e6 reach
    well below float resolution.
    """
    m = np.asarray(m, dtype=float)
    assert (m >= 1).all(), f"group mean below 1 in nonzero counts: {m.min()}"
    lo, hi = np.zeros_like(m), m.copy()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = ztp_mean(mid) < m
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    lam = 0.5 * (lo + hi)
    lam[m == 1] = 0.0
    return lam


def ztp_draw(lam, rng):
    """Exact ZTP draws: the first event of a unit-rate process on [0, lam]
    falls at t ~ Exp(1) truncated to [0, lam]; the rest are Poisson(lam - t)."""
    u = rng.uniform(np.exp(-lam), 1.0)
    t = np.minimum(-np.log(u), lam)
    return 1 + rng.poisson(lam - t)


def pearson_phi(y, g, n_groups):
    """Fit one ZTP lambda per group and return (phi, lambda per group)."""
    n = np.bincount(g, minlength=n_groups)
    assert (n > 0).all(), f"{int((n == 0).sum())} of {n_groups} groups are empty"
    lam = fit_lambda(np.bincount(g, weights=y, minlength=n_groups) / n)
    mu, var = ztp_mean(lam)[g], ztp_var(lam)[g]
    resid = y - mu
    degenerate = var <= 0
    assert np.allclose(resid[degenerate], 0), "nonzero residual in a lambda = 0 group"
    x2 = np.sum(resid[~degenerate] ** 2 / var[~degenerate])
    return float(x2 / (len(y) - n_groups)), lam


def analyse(name, path, rows, n_boot, rng):
    print(f"\n=== {name} ===", flush=True)
    df = read_counts(path)
    df["mpra_umis"] = pd.to_numeric(df["mpra_umis"], errors="coerce")
    n_all = len(df)
    df = df[df["mpra_umis"] > 0]
    assert (df["mpra_umis"] == np.round(df["mpra_umis"])).all(), f"{name}: non-integer counts"
    print(f"{len(df):,} nonzero of {n_all:,} rows, {df.cre_id.nunique():,} CREs, "
          f"{df.cell_type.nunique()} cell types", flush=True)

    for ct, sub in df.groupby("cell_type", observed=True):
        if len(sub) < MIN_ROWS or sub.cre_id.nunique() < MIN_CRES:
            print(f"  {str(ct)[:24]:26s} skipped (n={len(sub)}, "
                  f"cres={sub.cre_id.nunique()})", flush=True)
            continue
        n_ct = len(sub)
        gt1 = (sub["mpra_umis"] > 1).groupby(sub["cre_id"], observed=True).sum()
        sub = sub[sub["cre_id"].isin(gt1.index[gt1 >= MIN_GT1])]
        if sub.cre_id.nunique() < MIN_CRES:
            print(f"  {str(ct)[:24]:26s} skipped ({sub.cre_id.nunique()} CREs with "
                  f">= {MIN_GT1} counts above 1)", flush=True)
            continue
        y = sub["mpra_umis"].to_numpy(float)
        g, cres = pd.factorize(sub["cre_id"])
        k = len(cres)
        assert len(y) > k, f"{name} {ct}: no residual degrees of freedom"

        phi, lam = pearson_phi(y, g, k)
        null = np.array([pearson_phi(ztp_draw(lam[g], rng).astype(float), g, k)[0]
                         for _ in range(n_boot)])
        rows.append(dict(
            dataset=name, cell_type=str(ct), n_nonzero=len(y), n_cre=k,
            n_cre_all=len(gt1), frac_obs_used=len(y) / n_ct,
            mean_nonzero=float(y.mean()), phi=phi,
            phi_null_mean=float(null.mean()) if n_boot else np.nan,
            phi_null_max=float(null.max()) if n_boot else np.nan,
            phi_null_sd=float(null.std()) if n_boot else np.nan,
            frac_groups_lambda0=float((lam == 0).mean()),
            frac_obs_eq_1=float((y == 1).mean())))
        print(f"  {str(ct)[:24]:26s} n={len(y):>9,} cres={k:>5} phi={phi:>8.2f} "
              f"(null max {null.max() if n_boot else np.nan:.2f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(ALL_TABLES))
    ap.add_argument("--n-boot", type=int, default=200, dest="n_boot",
                    help="ZTP null draws per cell type")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "overdispersion_truncated.tsv")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for name in args.datasets:
        path = ALL_TABLES[name]
        if not path.exists():
            print(f"skip {name}: {path} not found", file=sys.stderr)
            continue
        analyse(name, path, rows, args.n_boot, rng)

    assert rows, "no cell types analysed"
    out = pd.DataFrame(rows)
    out.to_csv(args.out, sep="\t", index=False)
    print(f"\nwrote {args.out.name} ({len(out)} rows)")
    for ds, d in out.groupby("dataset", sort=False):
        print(f"{ds:9s} phi min {d.phi.min():.2f}, median {d.phi.median():.2f}, "
              f"max {d.phi.max():.2f}; largest null phi {d.phi_null_max.max():.2f} "
              f"({len(d)} cell types)")


if __name__ == "__main__":
    main()
