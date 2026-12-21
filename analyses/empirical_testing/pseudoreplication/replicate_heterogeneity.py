#!/usr/bin/env python3
"""Is the Lalanne et al. reanalysis inflated by pseudoreplication?

The activity reanalysis (activity_volcano.py) tests each (CRE, cell type)
against the pooled minimal-promoter reference by Mann-Whitney U on
(MPRA barcode, cell) rows, pooling the three biological replicates. That
treats every row as independent. If a CRE's effect varies between biological
replicates, or rows from the same cell are correlated, the pooled test
overstates its precision and calls too much -- the single-cell
pseudoreplication problem (Squair et al. 2021).

This measures it directly, per (CRE, cell type), as a meta-analysis over the
three biological replicates (A, B, 2B; each rep_id A1/A2 etc. is a lane of
one replicate):

  d_r   difference in mean UMIs per row, CRE minus reference, in replicate r
  se_r  its standard error from sampling within the replicate, computed two
        ways: rows independent ("naive"), and clustered by cell ("cell"),
        which allows rows of the same cell to be correlated
  Q     Cochran's heterogeneity statistic over the replicates; under
        "replicates differ only by sampling" it is chi-square on 2 df
  tau2  DerSimonian-Laird between-replicate variance of the effect
  inflation = se_random / se_fixed, the factor by which pooling cells as
        independent understates the standard error of the pooled effect

Q's chi-square reference rests on the se_r being right, so it is also
calibrated empirically: biological-replicate labels are permuted across
cells within each cell type (whole cells move, so within-cell structure is
kept), which removes any true replicate effect, and the fraction of pairs with
p_Q < 0.05 is recomputed.

Calls are then remade three ways and compared with the published 58 and the
143 MWU calls (published_comparison/output/lalanne_active_cre_comparison.tsv):
  fixed   pooled z-test, cell-clustered se (the cell-level analysis, on means)
  random  DerSimonian-Laird random-effects z-test (replicate-aware)
  pbulk   Welch t-test on the three per-replicate means (as in the benchmark)
A CRE is active if any cell type is BH-significant (alpha 0.05, BH across all
pairs) and up, matching lalanne_active_cres.py.

Differences in means stand in for the MWU contrast: the question is whether
the contrast is stable across replicates, not which location statistic
measures it.

    python replicate_heterogeneity.py --table <shendure_processed.tsv>
        --published <lalanne_active_cre_comparison.tsv> --out <dir>
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

# Per dataset: negative controls (activity_volcano.py) and the biological
# replicate of each rep_id. Lalanne et al.'s rep_ids are lanes (A1, A2 are
# lanes of replicate A); Zhao et al.'s are the replicates themselves.
DATASETS = {
    "shendure": {"neg": ["minP", "noP"], "bio": lambda r: r.str.replace(r"\d+$", "", regex=True),
                 "reps": ["2B", "A", "B"]},
    "cohen": {"neg": ["wt_1", "wt_2"], "bio": lambda r: r.astype(str), "reps": ["1", "2"]},
}
NEG_CONTROLS = DATASETS["shendure"]["neg"]   # kept for importers
ALPHA = 0.05
MIN_ROWS = 10                    # rows per (CRE or reference, cell type, replicate)
MIN_CELLS = 5                    # cells per same, so a clustered se exists
N_PERM = 20
SEED = 20261220


def bh(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def group_stats(d):
    """Per (cell_type, bio_rep, cre): mean UMIs per row, naive and
    cell-clustered variance of that mean, rows, cells."""
    per_cell = (d.groupby(["cell_type", "bio_rep", "cre", "cell_bc"], observed=True)
                  ["umis"].agg(y="sum", m="size").reset_index())
    g = per_cell.groupby(["cell_type", "bio_rep", "cre"], observed=True)
    out = g.agg(Y=("y", "sum"), M=("m", "sum"), C=("y", "size")).reset_index()
    out["mean"] = out.Y / out.M
    # cluster-robust variance of a ratio mean: sum_c (y_c - mean m_c)^2 / M^2 * C/(C-1)
    per_cell = per_cell.merge(out[["cell_type", "bio_rep", "cre", "mean"]],
                              on=["cell_type", "bio_rep", "cre"], how="left", validate="m:1")
    per_cell["r2"] = (per_cell.y - per_cell["mean"] * per_cell.m) ** 2
    r2 = per_cell.groupby(["cell_type", "bio_rep", "cre"], observed=True)["r2"].sum().rename("r2")
    out = out.merge(r2.reset_index(), on=["cell_type", "bio_rep", "cre"], how="left", validate="1:1")
    out["var_cell"] = out.r2 / out.M ** 2 * out.C / np.maximum(out.C - 1, 1)
    # naive: rows independent
    rows = d.groupby(["cell_type", "bio_rep", "cre"], observed=True)["umis"].var(ddof=1)
    out = out.merge(rows.rename("row_var").reset_index(),
                    on=["cell_type", "bio_rep", "cre"], how="left", validate="1:1")
    out["var_naive"] = out.row_var / out.M
    return out


def meta(gs, reps):
    """Per (cell_type, cre) contrast against the reference, across replicates."""
    ref = gs[gs.cre == "reference"].set_index(["cell_type", "bio_rep"])
    cre = gs[gs.cre != "reference"]
    ok = (cre.M >= MIN_ROWS) & (cre.C >= MIN_CELLS)
    cre = cre[ok].join(ref[["mean", "var_cell", "var_naive", "M", "C"]],
                       on=["cell_type", "bio_rep"], rsuffix="_ref")
    cre = cre[(cre.M_ref >= MIN_ROWS) & (cre.C_ref >= MIN_CELLS)]
    cre["d"] = cre["mean"] - cre["mean_ref"]
    cre["v_cell"] = cre.var_cell + cre.var_cell_ref
    cre["v_naive"] = cre.var_naive + cre.var_naive_ref
    # log fold change per replicate (delta-method variance), so a replicate-wide
    # scale difference (depth, capture) is not counted as heterogeneity
    pos = (cre["mean"] > 0) & (cre["mean_ref"] > 0)
    cre["d_lr"] = np.where(pos, np.log(cre["mean"].where(pos, 1.0)) - np.log(cre["mean_ref"].where(pos, 1.0)), np.nan)
    cre["v_lr"] = np.where(pos, cre.var_cell / cre["mean"].where(pos, 1.0) ** 2
                           + cre.var_cell_ref / cre["mean_ref"].where(pos, 1.0) ** 2, np.nan)
    # every replicate present, and a positive variance, or the pair is dropped
    full = cre.groupby(["cell_type", "cre"], observed=True)["bio_rep"].transform("nunique") == len(reps)
    cre = cre[full & (cre.v_cell > 0) & (cre.v_naive > 0) & (cre.v_lr > 0)]
    full = cre.groupby(["cell_type", "cre"], observed=True)["bio_rep"].transform("nunique") == len(reps)
    cre = cre[full]

    rows = []
    for (ct, c), s in cre.groupby(["cell_type", "cre"], observed=True):
        rec = dict(cell_type=ct, cre=c)
        for kind in ("cell", "naive", "lr"):
            d = (s.d_lr if kind == "lr" else s.d).to_numpy()
            v = s[f"v_{kind}"].to_numpy()
            w = 1.0 / v
            fe = np.sum(w * d) / w.sum()
            q = float(np.sum(w * (d - fe) ** 2))
            df = len(d) - 1
            c_dl = w.sum() - np.sum(w ** 2) / w.sum()
            tau2 = max(0.0, (q - df) / c_dl)
            wr = 1.0 / (v + tau2)
            re = np.sum(wr * d) / wr.sum()
            se_fe, se_re = np.sqrt(1.0 / w.sum()), np.sqrt(1.0 / wr.sum())
            rec.update({f"q_{kind}": q, f"p_q_{kind}": float(stats.chi2.sf(q, df)),
                        f"tau2_{kind}": tau2, f"inflation_{kind}": se_re / se_fe,
                        f"fe_{kind}": fe, f"se_fe_{kind}": se_fe,
                        f"re_{kind}": re, f"se_re_{kind}": se_re})
        # pseudobulk: Welch t on the per-replicate means
        t = stats.ttest_ind(s["mean"].to_numpy(), s["mean_ref"].to_numpy(), equal_var=False)
        rec.update(n_reps_up_lr=int((s.d_lr > 0).sum()),
                   pbulk_t=float(t.statistic), p_pbulk=float(t.pvalue),
                   mean_d=float(s.d.mean()), rows=int(s.M.sum()), cells=int(s.C.sum()))
        rows.append(rec)
    out = pd.DataFrame(rows)
    assert len(out), "no (CRE, cell type) pair has every replicate"
    return out


def calls(m):
    """Active CREs per method: BH across all pairs, significant and up in any cell type."""
    res = {}
    for name, p, eff in (
            ("fixed", 2 * stats.norm.sf(np.abs(m.fe_cell / m.se_fe_cell)), m.fe_cell),
            ("random", 2 * stats.norm.sf(np.abs(m.re_cell / m.se_re_cell)), m.re_cell),
            ("fixed_lfc", 2 * stats.norm.sf(np.abs(m.fe_lr / m.se_fe_lr)), m.fe_lr),
            ("random_lfc", 2 * stats.norm.sf(np.abs(m.re_lr / m.se_re_lr)), m.re_lr),
            ("pbulk", m.p_pbulk.to_numpy(), m.mean_d)):
        q = bh(p)
        res[name] = set(m.cre[(q < ALPHA) & (eff.to_numpy() > 0)])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=pathlib.Path, required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="shendure")
    ap.add_argument("--published", type=pathlib.Path, default=None,
                    help="Lalanne et al. comparison table; shendure only")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(a.table, sep="\t", usecols=["rep_id", "cre_id", "cell_type", "cell_bc", "umis_mpra_bc"])
    n_in = len(d)
    d = d.rename(columns={"umis_mpra_bc": "umis", "cre_id": "cre"})
    d["umis"] = pd.to_numeric(d.umis, errors="raise")
    assert d.notna().all().all(), "nulls in the count table"
    cfg = DATASETS[a.dataset]
    d["rep_id"] = d.rep_id.astype(str)
    d["bio_rep"] = cfg["bio"](d.rep_id)
    reps = sorted(d.bio_rep.unique())
    assert reps == cfg["reps"], f"unexpected biological replicates: {reps}"
    # a cell barcode is only unique within a replicate (Zhao et al. reuses them)
    d["cell_bc"] = d.rep_id + "_" + d.cell_bc.astype(str)
    neg = cfg["neg"]
    assert d.cre.isin(neg).any(), f"no negative-control rows ({neg})"
    d.loc[d.cre.isin(neg), "cre"] = "reference"
    assert len(d) == n_in
    print(f"{n_in:,} rows, {d.cell_bc.nunique():,} cells, replicates {reps}, "
          f"{(d.cre != 'reference').groupby(d.cre).any().sum()} CREs", flush=True)

    m = meta(group_stats(d), reps)
    m.to_csv(a.out / "replicate_heterogeneity.tsv", sep="\t", index=False)
    print(f"{len(m):,} (CRE, cell type) pairs with all {len(reps)} replicates", flush=True)

    # empirical calibration of Q: permute replicate labels across whole cells
    rng = np.random.default_rng(SEED)
    cells = d[["cell_bc", "cell_type", "bio_rep"]].drop_duplicates("cell_bc")
    perm_frac = []
    for i in range(N_PERM):
        lab = cells.groupby("cell_type", observed=True)["bio_rep"].transform(
            lambda x: rng.permutation(x.to_numpy()))
        dp = d.drop(columns="bio_rep").merge(
            cells.assign(bio_rep=lab.to_numpy())[["cell_bc", "bio_rep"]],
            on="cell_bc", how="left", validate="m:1")
        assert len(dp) == len(d)
        mp = meta(group_stats(dp), reps)
        perm_frac.append(((mp.p_q_cell < ALPHA).mean(), (mp.p_q_naive < ALPHA).mean(),
                          (mp.p_q_lr < ALPHA).mean()))
        print(f"  permutation {i + 1}/{N_PERM}: frac p_Q<0.05 cell {perm_frac[-1][0]:.3f} "
              f"naive {perm_frac[-1][1]:.3f}", flush=True)
    perm_frac = np.array(perm_frac)

    if a.published is None:
        z = m.fe_lr / m.se_fe_lr
        near_null = 2 * stats.norm.sf(np.abs(z)) > 0.2
        lines = [f"pairs: {len(m)}",
                 f"frac p_Q < 0.05, log fold change: {(m.p_q_lr < ALPHA).mean():.3f}"
                 f"   (permuted labels: mean {perm_frac[:, 2].mean():.3f}, max {perm_frac[:, 2].max():.3f})",
                 f"se inflation (random / fixed), log fold change: median {m.inflation_lr.median():.2f}, "
                 f"90th pct {m.inflation_lr.quantile(0.9):.2f}"]
        for label, sel in (("all pairs", np.ones(len(m), bool)), ("near-null (fixed p > 0.2)", near_null),
                           ("clearly active (fixed p < 1e-6)", 2 * stats.norm.sf(np.abs(z)) < 1e-6)):
            t = np.sqrt(m.tau2_lr[sel])
            lines.append(f"tau (log fold change), {label:32s} n={int(sel.sum()):4d}: median {t.median():.3f}, "
                         f"mean {t.mean():.3f}, 75th {t.quantile(.75):.3f}, 90th {t.quantile(.9):.3f}, "
                         f"frac 0 {(t == 0).mean():.2f}")
        text = "\n".join(lines)
        print("\n" + text)
        (a.out / f"replicate_heterogeneity_{a.dataset}_summary.txt").write_text(text + "\n")
        m.to_csv(a.out / f"replicate_heterogeneity_{a.dataset}.tsv", sep="\t", index=False)
        return
    pub = pd.read_csv(a.published, sep="\t")
    assert pub.published_active.sum() == 58 and pub.called_here.sum() == 143, \
        f"published/MWU counts changed: {pub.published_active.sum()}, {pub.called_here.sum()}"
    published, mwu = set(pub.CRE_id[pub.published_active]), set(pub.CRE_id[pub.called_here])
    extra = mwu - published

    c = calls(m)
    lines = [
        f"pairs: {len(m)}",
        "",
        "heterogeneity between biological replicates (Cochran's Q, 2 df)",
        f"  frac p_Q < 0.05, cell-clustered se : {(m.p_q_cell < ALPHA).mean():.3f}"
        f"   (permuted labels: mean {perm_frac[:, 0].mean():.3f}, max {perm_frac[:, 0].max():.3f})",
        f"  frac p_Q < 0.05, rows independent  : {(m.p_q_naive < ALPHA).mean():.3f}"
        f"   (permuted labels: mean {perm_frac[:, 1].mean():.3f}, max {perm_frac[:, 1].max():.3f})",
        f"  frac p_Q < 0.05, log fold change   : {(m.p_q_lr < ALPHA).mean():.3f}"
        f"   (permuted labels: mean {perm_frac[:, 2].mean():.3f}, max {perm_frac[:, 2].max():.3f})",
        f"  se inflation (random / fixed), log fold change: median {m.inflation_lr.median():.2f}, "
        f"90th pct {m.inflation_lr.quantile(0.9):.2f}",
        f"  se inflation (random / fixed), cell-clustered: median {m.inflation_cell.median():.2f}, "
        f"90th pct {m.inflation_cell.quantile(0.9):.2f}",
        f"  cell-clustered se / naive se (fixed): median {(m.se_fe_cell / m.se_fe_naive).median():.2f}",
        "",
        "active CREs (any cell type, BH < 0.05, up)",
        f"  published (Lalanne et al.)         : {len(published)}",
        f"  MWU, pooled rows (manuscript)      : {len(mwu)}   extra over published: {len(extra)}",
    ]
    for name in ("fixed", "random", "fixed_lfc", "random_lfc", "pbulk"):
        s = c[name]
        lines.append(f"  {name:10s}: {len(s):3d}   of published {len(s & published):2d}/58   "
                     f"of MWU {len(s & mwu):3d}/143   of the {len(extra)} extra {len(s & extra):2d}")
    mwu_tsv = a.published.parent.parent.parent / "activity_volcano/output/shendure/shendure_activity_mwu.tsv"
    if mwu_tsv.exists():
        mw = pd.read_csv(mwu_tsv, sep="\t")
        mw = mw[(mw.bh_p < ALPHA) & (mw.log2_fc > 0)]
        best = mw.sort_values("p_value").drop_duplicates("comparison_CRE")
        j = best.merge(m, left_on=["comparison_CRE", "comparison_cell_type"],
                       right_on=["cre", "cell_type"], how="inner", validate="1:1")
        for label, keep in (("published", j.comparison_CRE.isin(published)),
                            ("extra", j.comparison_CRE.isin(extra))):
            sub = j[keep]
            lines.append(f"  MWU-called {label:9s} CREs, most significant cell type, replicates up "
                         f"(lfc>0): 3/3 {int((sub.n_reps_up_lr == 3).sum())}, 2/3 "
                         f"{int((sub.n_reps_up_lr == 2).sum())}, <=1/3 {int((sub.n_reps_up_lr <= 1).sum())}"
                         f"  (n={len(sub)})")
    text = "\n".join(lines)
    print("\n" + text)
    (a.out / "replicate_heterogeneity_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
