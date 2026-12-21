"""Activity tests that respect biological replicates.

Cell-level tests (MWU, t-test) treat every (MPRA barcode, cell) row as
independent. If a CRE's activity varies between biological replicates, that
overstates their precision and they over-reject (the replicate-effect 5x5
runs: MWU FPR 0.12 in the Lalanne et al. regime and 0.66 in Zhao et al. at a
between-replicate SD of 0.2). Two tests here account for it.

moderated_pseudobulk
    Needs >= 2 biological replicates. Per cell type and replicate, the log
    fold change of each CRE over the reference measured in the same
    replicate (paired, so replicate-wide shifts such as depth cancel). Each
    CRE's variance across replicates is shrunk toward a prior that depends on
    abundance and is estimated from all CREs of the cell type, as in limma's
    eBayes with trend (Smyth 2004). A moderated t across replicates.

replicate_robust
    For designs with any number of replicates, including one. The log fold
    change pooled over all cells, its variance clustered by cell, plus
    tau^2 / R for an external between-replicate SD tau that the design may be
    unable to estimate itself. With tau = 0 it is the cell-level test.

Both take a long table with columns rep_id, cell_bc, cell_type, cre_id,
mpra_umis, and test every (cell type, CRE) against `reference` in the same
cell type. `bio_groups` maps rep_id to biological replicate (lanes of one
replicate share it); None makes every rep_id its own replicate.
"""
import numpy as np
import pandas as pd
from scipy import special, stats

PSEUDOCOUNT = 0.5


def _bio(data, bio_groups):
    rep = data["rep_id"].astype(str)
    if bio_groups is None:
        return rep
    bio = rep.map(pd.Series(bio_groups).astype(str))
    assert bio.notna().all(), f"bio_groups lacks rep_ids {sorted(set(rep[bio.isna()]))}"
    return bio


def _group_means(data, bio_groups):
    """Per (cell_type, bio_rep, cre_id): rows M, summed UMIs Y, cells C, and
    the cell-clustered variance of Y/M."""
    d = pd.DataFrame({
        "cell_type": data["cell_type"].astype(str).to_numpy(),
        "bio_rep": _bio(data, bio_groups).to_numpy(),
        "cre_id": data["cre_id"].astype(str).to_numpy(),
        # a cell barcode is unique only within its rep_id
        "cell": (data["rep_id"].astype(str) + "_" + data["cell_bc"].astype(str)).to_numpy(),
        "y": pd.to_numeric(data["mpra_umis"]).to_numpy(dtype=float),
    })
    keys = ["cell_type", "bio_rep", "cre_id"]
    per_cell = d.groupby(keys + ["cell"], observed=True)["y"].agg(y="sum", m="size").reset_index()
    g = per_cell.groupby(keys, observed=True).agg(Y=("y", "sum"), M=("m", "sum"), C=("y", "size")).reset_index()
    per_cell = per_cell.merge(g, on=keys, how="left", validate="m:1")
    per_cell["r2"] = (per_cell.y - per_cell.Y / per_cell.M * per_cell.m) ** 2
    r2 = per_cell.groupby(keys, observed=True)["r2"].sum().rename("r2").reset_index()
    g = g.merge(r2, on=keys, how="left", validate="1:1")
    g["var_mean"] = g.r2 / g.M ** 2 * g.C / np.maximum(g.C - 1, 1)
    assert len(g) and (g.M > 0).all()
    return g


def _trigamma_inverse(x):
    """Solve trigamma(y) = x for y > 0 (limma's trigammaInverse, Newton)."""
    x = np.asarray(x, dtype=float)
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1.0 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.all(-dif / y < 1e-8):
            break
    return y


def _squeeze_var(s2, df, covariate):
    """Empirical Bayes prior for sample variances s2 on df degrees of freedom
    (limma fitFDist), with a lowess trend in `covariate`. Returns (d0, s0^2)
    with s0^2 one per variance."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    s2 = np.maximum(np.asarray(s2, dtype=float), 1e-12)
    z = np.log(s2)
    e = z - special.digamma(df / 2) + np.log(df / 2)
    if len(e) >= 10:
        emean = lowess(e, covariate, frac=0.5, return_sorted=False)
        n_par = 4
    else:
        emean = np.full_like(e, e.mean())
        n_par = 1
    evar = np.sum((e - emean) ** 2) / max(len(e) - n_par, 1) - special.polygamma(1, df / 2)
    if evar > 0:
        d0 = 2 * _trigamma_inverse(evar)
        s0 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0 = np.inf
        s0 = np.exp(emean)
    return float(d0), s0


def moderated_pseudobulk(data, bio_groups=None, reference="reference"):
    """Paired, moderated pseudobulk test of each (cell type, CRE) against the
    reference. Returns cell_type, cre_id, lfc (natural log), t, df,
    p_value, n_reps; pairs lacking any replicate are dropped."""
    g = _group_means(data, bio_groups)
    g["logmean"] = np.log((g.Y + PSEUDOCOUNT) / (g.M + 1.0))
    ref = g[g.cre_id == reference][["cell_type", "bio_rep", "logmean"]].rename(columns={"logmean": "ref"})
    cre = g[g.cre_id != reference].merge(ref, on=["cell_type", "bio_rep"], how="inner", validate="m:1")
    cre["d"] = cre.logmean - cre.ref
    out = []
    for ct, s in cre.groupby("cell_type", observed=True):
        reps = s.bio_rep.nunique()
        assert reps >= 2, f"{ct}: moderated pseudobulk needs >= 2 biological replicates, has {reps}"
        w = s.groupby("cre_id", observed=True).agg(lfc=("d", "mean"), s2=("d", "var"),
                                                    n=("d", "size"), A=("logmean", "mean")).reset_index()
        w = w[w.n == reps]
        df = reps - 1
        d0, s0 = _squeeze_var(w.s2.to_numpy(), df, w.A.to_numpy())
        if np.isinf(d0):
            post, df_tot = s0, np.inf
        else:
            post = (d0 * s0 + df * w.s2.to_numpy()) / (d0 + df)
            df_tot = d0 + df
        t = w.lfc.to_numpy() / np.sqrt(post / reps)
        p = 2 * (stats.norm.sf(np.abs(t)) if np.isinf(df_tot) else stats.t.sf(np.abs(t), df_tot))
        out.append(pd.DataFrame({"cell_type": ct, "cre_id": w.cre_id.to_numpy(), "lfc": w.lfc.to_numpy(),
                                 "t": t, "df": df_tot, "p_value": p, "n_reps": reps, "prior_df": d0}))
    res = pd.concat(out, ignore_index=True)
    assert res.p_value.between(0, 1).all()
    return res


def replicate_robust(data, tau, bio_groups=None, reference="reference"):
    """Pooled cell-level log fold change of each (cell type, CRE) against the
    reference, variance clustered by cell plus tau^2 / R. Returns cell_type,
    cre_id, lfc, z, p_value, n_reps."""
    g = _group_means(data, bio_groups)
    keys = ["cell_type", "cre_id"]
    reps = g.groupby(keys, observed=True)["bio_rep"].nunique().rename("n_reps")
    # pool replicates: the clustered variance of a ratio mean adds over disjoint cells
    pooled = g.assign(v_num=g.var_mean * g.M ** 2).groupby(keys, observed=True).agg(
        Y=("Y", "sum"), M=("M", "sum"), v_num=("v_num", "sum")).reset_index()
    pooled = pooled.merge(reps.reset_index(), on=keys, how="left", validate="1:1")
    pooled["mean"] = (pooled.Y + PSEUDOCOUNT) / (pooled.M + 1.0)
    pooled["v_log"] = pooled.v_num / pooled.M ** 2 / pooled["mean"] ** 2
    ref = pooled[pooled.cre_id == reference][["cell_type", "mean", "v_log"]].rename(
        columns={"mean": "ref_mean", "v_log": "ref_v"})
    cre = pooled[pooled.cre_id != reference].merge(ref, on="cell_type", how="inner", validate="m:1")
    lfc = np.log(cre["mean"]) - np.log(cre.ref_mean)
    var = cre.v_log + cre.ref_v + tau ** 2 / cre.n_reps
    z = lfc / np.sqrt(var)
    res = pd.DataFrame({"cell_type": cre.cell_type, "cre_id": cre.cre_id, "lfc": lfc, "z": z,
                        "p_value": 2 * stats.norm.sf(np.abs(z)), "n_reps": cre.n_reps})
    assert res.p_value.between(0, 1).all()
    return res
