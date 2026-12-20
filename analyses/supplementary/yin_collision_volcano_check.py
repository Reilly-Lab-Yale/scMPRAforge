#!/usr/bin/env python3
"""Is the abundance bias in the Yin et al. (seelig) activity volcano caused by
barcode collisions or by something fixed to the CRE?

The volcano (empirical_testing/activity_volcano) compares each CRE with the
pooled negative controls ("reference") within a cell type by MWU on positive
UMI counts per (cell, barcode) observation, with
    fold_change = (expm1(mean log1p u_CRE) + 0.01) / (expm1(mean log1p u_ref) + 0.01).
Its log2 FC rises with the CRE's library DNA count. Two explanations:

  collisions  - a barcode delivered more than once to a cell has its UMIs
                summed, so an observed barcode carries on average
                lambda/(1-exp(-lambda)) copies, lambda = K_i * p_b. Abundant
                barcodes are inflated, and more so in cells with more
                deliveries.
  confound    - something fixed to the CRE (synthesis, sequence) that tracks
                library abundance and real activity together. Independent of
                deliveries per cell.

Test A (calibration-free): tertiles of cells by distinct barcodes observed
per cell, D_i (a proxy for deliveries), within each cell type. Recompute the
per-CRE log2 FC against the reference *within the tertile* (the reference
also moves with D_i), and regress log2 FC on log2 DNA. Collisions predict the
slope rises with tertile; a CRE-fixed confound predicts a flat slope.
A depth effect can mimic a rising slope: the log1p summary compresses fold
changes when most counts are 1, so the slope can grow with tertile just
because the whole log2 FC range widens. The slope is therefore also reported
relative to the across-CRE SD of log2 FC, and with bulk MPRA activity
(GEO RNA/DNA, which collisions cannot touch) as a covariate.

Test B (collision correction): K = mean deliveries per cell over a grid, per
cell K_i = K * D_i / mean(D) (mean over all cells of both cell types),
lambda_ib = K_i * p_b, and each observation's UMIs divided by
lambda/(1-exp(-lambda)). Report the slope against K and where it crosses 0.

Test C (bulk, side check): bulk log2(RNA/DNA) against log2 DNA from the same
GEO table. Bulk activity is normalised per barcode pool and has no
collisions, so a CRE-fixed confound that raises activity with abundance would
show here too.

    /opt/anaconda3/envs/tz-metal/bin/python yin_collision_volcano_check.py
        -> output/yin_collision_volcano_{repro,tertiles,tertile_diff,kgrid,kfloor,bulk,kanchor}.tsv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
REPO = HERE.parents[1]
UMI_TSV = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/seelig/seelig_scmpra_umiwise.tsv.gz")
UMI_MD5 = "746c141d389bf8f09fb7d02c1e39d9f6"   # Bouchet copy, checked 2026-12-20
DNA_CSV = REPO / "analyses/preprocessing/seelig/data/GSE269036_R1-MPRA_processed_data.csv.gz"
VOLCANO = REPO / "analyses/empirical_testing/activity_volcano/output/seelig/seelig_activity_mwu.tsv"
NEG_CONTROLS = [   # activity_volcano.py, seelig entry
    "AACGCCCTCCACGGATGGGCCGGCCAATAAGAAGCGTTAGCGGACTCATGCGTTACGCGCCTCCGAGTTATGGGGGGGGAGGCGCGTATCTCGTGGAGAAGAAGCGATGTAACGCTTGGGCGATAAGCTTATAAGGAAGATATTT",
    "CCCTCGGAGTTAATAAGATACGCGGATCGATATCGGCTTGAAGAAGCGTATCTTATCTTCAGATGGGGATGTCGCGCATCCACCCAGTGGGCACCGCCGCTATAGAAGGGTGATAACGCTTCTCAGCCTTCAGGCTCTGGGTCTT",
]
PSEUDO = 0.01            # MWU fold-change pseudocount (core._mwu_row_fn)
BC_PER_CRE = 5
K_GRID = [74, 100, 150, 200, 300, 500, 800]
K_EXTRA = [25, 50, 60, 1200, 2000, 3000, 5000]   # outside the requested grid, to locate a crossing
C_GRID = [1.0, 1.25, 1.5, 2.0, 3.0]   # detection inflation over the per-cell delivery floor
N_BOOT = 2000
SEED = 20261220


def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load():
    got = md5(UMI_TSV)
    assert got == UMI_MD5, f"UMI table md5 {got} != Bouchet {UMI_MD5}"
    d = pd.read_csv(UMI_TSV, sep="\t")
    assert d.shape == (760452, 6), f"unexpected UMI table shape {d.shape}"
    assert (d["umis_mpra_bc"] > 0).all(), "UMI table should carry positive counts only"
    assert not d.duplicated(["cell_bc", "rep_id", "mpra_bc"]).any(), "duplicate (cell, barcode) rows"
    assert d["rep_id"].nunique() == 1, f"expected one replicate, got {d['rep_id'].unique()}"
    assert d.groupby("cell_bc")["cell_type"].nunique().max() == 1, "cell with two cell types"
    n_neg = d["cre_id"].isin(NEG_CONTROLS).sum()
    assert n_neg > 0, "negative controls absent"
    d["cre"] = np.where(d["cre_id"].isin(NEG_CONTROLS), "reference", d["cre_id"])
    d["u"] = d["umis_mpra_bc"].astype(float)
    # D_i: distinct barcodes observed per cell (every row is one distinct barcode).
    d["D"] = d.groupby("cell_bc")["mpra_bc"].transform("size")
    return d


def load_dna(d):
    g = pd.read_csv(DNA_CSV)
    assert len(g) == 1346, f"GEO rows {len(g)}"
    bcs = g["barcodes"].str.findall(r"[ACGT]+")
    assert (bcs.str.len() == BC_PER_CRE).all(), "GEO CRE without 5 barcodes"
    lib = pd.DataFrame({"cre_id": np.repeat(g["enhancer_sequence"].to_numpy(), BC_PER_CRE),
                        "mpra_bc": np.concatenate(bcs.to_numpy()),
                        "dna_cre": np.repeat(g["R1-MPRA_DNA"].to_numpy(float), BC_PER_CRE)})
    assert lib["mpra_bc"].is_unique and len(lib) == 6730, f"library barcodes {len(lib)}"
    # p_b: DNA is reported per CRE, so each of its 5 barcodes gets DNA/5.
    lib["p_b"] = lib["dna_cre"] / BC_PER_CRE
    lib["p_b"] /= lib["p_b"].sum()
    obs = d[["mpra_bc", "cre_id"]].drop_duplicates()
    m = obs.merge(lib, on="mpra_bc", how="left", suffixes=("", "_geo"))
    assert len(m) == len(obs), f"barcode merge grew rows {len(obs)} -> {len(m)}"
    assert m["p_b"].notna().all(), f"{m['p_b'].isna().sum()} observed barcodes missing from GEO"
    assert (m["cre_id"] == m["cre_id_geo"]).all(), "barcode -> CRE mapping disagrees with GEO"
    cre = g.set_index("enhancer_sequence")
    rna = {ct: cre[[f"R1-MPRA_{ct}_replicate1", f"R1-MPRA_{ct}_replicate2"]].mean(axis=1)
           for ct in ["HepG2", "K562"]}
    bulk = pd.DataFrame({"log2_dna": np.log2(cre["R1-MPRA_DNA"].astype(float)),
                         **{f"bulk_log2_act_{ct}": np.log2(rna[ct] / cre["R1-MPRA_DNA"]) for ct in rna}})
    assert np.isfinite(bulk.to_numpy()).all(), "non-finite bulk activity (zero counts?)"
    return lib.set_index("mpra_bc")["p_b"], bulk


def log2_fc(d, ucol="u", allow_no_ref=False):
    """Per (cell_type, CRE) log2 fold change vs the pooled reference, volcano formula.

    log2 FC = log2(s_CRE + 0.01) - log2(s_ref + 0.01): the reference is one
    constant per cell type (and per subset of cells), so it shifts every CRE
    equally and cannot change a slope, rho or decile gap across CREs. Where a
    subset holds no reference observations (allow_no_ref), the constant is
    taken as 0 and ref_mean is NaN; only across-CRE statistics are then valid.
    """
    s = d.assign(l=np.log1p(d[ucol])).groupby(["cell_type", "cre"])["l"].mean()
    s = np.expm1(s)
    out = []
    for ct, sub in s.groupby(level="cell_type"):
        sub = sub.droplevel("cell_type")
        has_ref = "reference" in sub.index
        assert has_ref or allow_no_ref, f"{ct}: no reference observations"
        ref = sub["reference"] if has_ref else np.nan
        sub = sub.drop("reference") if has_ref else sub
        shift = np.log2(ref + PSEUDO) if has_ref else 0.0
        out.append(pd.DataFrame({"cell_type": ct, "cre_id": sub.index,
                                 "log2_fc": np.log2(sub.to_numpy() + PSEUDO) - shift,
                                 "ref_mean": ref}))
    return pd.concat(out, ignore_index=True)


def reproduce(d):
    v = pd.read_csv(VOLCANO, sep="\t")
    mine = log2_fc(d)
    m = v.merge(mine, left_on=["comparison_CRE", "comparison_cell_type"],
                right_on=["cre_id", "cell_type"], how="inner")
    assert len(m) == len(v), f"volcano rows {len(v)} matched {len(m)}"
    rel = np.abs(2 ** m["log2_fc_y"] / m["fold_change"] - 1)
    assert rel.max() < 1e-9, f"fold change not reproduced: max rel diff {rel.max():.3g}"
    print(f"reproduced {len(m)} volcano fold changes, max rel diff {rel.max():.2e}", flush=True)
    return pd.DataFrame({"n_rows": [len(m)], "max_rel_diff_fold_change": [rel.max()]})


def ols(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def stats(fc, bulk, ct, rng, idx=None):
    """Slope / rho of log2 FC vs log2 DNA across CREs in one cell type."""
    m = fc.merge(bulk, left_on="cre_id", right_index=True, how="inner")
    assert len(m) == len(fc), f"DNA merge lost CREs {len(fc)} -> {len(m)}"
    x, y = m["log2_dna"].to_numpy(), m["log2_fc"].to_numpy()
    a = m[f"bulk_log2_act_{ct}"].to_numpy()
    n = len(x)
    idx = rng.integers(0, n, size=(N_BOOT, n)) if idx is None else idx
    boot = np.array([ols(x[i], y[i]) for i in idx])
    X = np.column_stack([np.ones(n), x, a])
    beta_adj = np.linalg.lstsq(X, y, rcond=None)[0][1]
    q = np.quantile(x, [0.4, 0.6, 0.9])
    mid = np.median(y[(x >= q[0]) & (x < q[1])])
    top = np.median(y[x >= q[2]])
    sd = float(y.std(ddof=1))
    slope = ols(x, y)
    return {"n_cre": n,
            "slope_log2fc_per_log2dna": slope,
            "slope_ci_lo": float(np.quantile(boot, 0.025)),
            "slope_ci_hi": float(np.quantile(boot, 0.975)),
            "spearman_rho": float(spearmanr(x, y)[0]),
            "sd_log2fc": sd,
            "slope_per_sd_log2fc": slope / sd,
            "slope_adj_bulk_activity": float(beta_adj),
            "median_log2fc_top_decile_dna": float(top),
            "median_log2fc_mid_40_60_dna": float(mid),
            "gap_top_minus_mid_log2fc": float(top - mid)}, boot, idx


def tertiles(cells, scheme):
    """Tertile 1..3 per cell, cells ordered by D_i (ties broken by order).

    cells: equal numbers of cells per tertile.
    obs:   equal numbers of (cell, barcode) observations per tertile, i.e. cut
           at 1/3 and 2/3 of the cumulative sum of D_i. D_i is so skewed
           (median 11, mean 74, max 3,664) that equal-cell tertiles put ~95%
           of observations in tertile 3.
    """
    r = cells.rank(method="first")
    if scheme == "cells":
        return pd.qcut(r, 3, labels=[1, 2, 3]).astype(int)
    assert scheme == "obs", scheme
    srt = cells.loc[r.sort_values().index]
    cum = srt.cumsum() / srt.sum()
    t = pd.Series(np.where(cum <= 1 / 3, 1, np.where(cum <= 2 / 3, 2, 3)), index=srt.index)
    return t.loc[cells.index]


def test_a(d, bulk, rng):
    rows, diffs = [], []
    for scheme in ["cells", "obs"]:
        r_, d_ = test_a_scheme(d, bulk, rng, scheme)
        rows.append(r_)
        diffs.append(d_)
    return pd.concat(rows, ignore_index=True), pd.concat(diffs, ignore_index=True)


def test_a_scheme(d, bulk, rng, scheme):
    rows, diffs = [], []
    for ct, sub in d.groupby("cell_type"):
        cells = sub.groupby("cell_bc")["D"].first()
        terc = tertiles(cells, scheme)
        assert set(terc) == {1, 2, 3}, f"{ct} {scheme}: tertiles {set(terc)}"
        sub = sub.assign(tertile=sub["cell_bc"].map(terc))
        boots, idx = {}, None
        cre_sets = []
        fcs = {}
        for t in [1, 2, 3]:
            fc = log2_fc(sub[sub["tertile"] == t], allow_no_ref=True)
            fcs[t] = fc
            cre_sets.append(set(fc["cre_id"]))
        # Same CRE set in every tertile so the bootstrap pairs CREs across tertiles.
        common = sorted(set.intersection(*cre_sets))
        for t in [1, 2, 3]:
            st = sub[sub["tertile"] == t]
            fc = fcs[t].set_index("cre_id").loc[common].reset_index()
            r, boots[t], idx = stats(fc, bulk, ct, rng, idx)
            tc = cells[terc == t]
            rows.append({"split": scheme, "cell_type": ct, "tertile": t, "n_cells": len(tc),
                         "D_min": int(tc.min()), "D_max": int(tc.max()),
                         "D_median": float(tc.median()), "n_obs": len(st),
                         "mean_umis_per_obs": float(st["u"].mean()),
                         "frac_obs_umis_eq_1": float((st["u"] == 1).mean()),
                         "ref_n_obs": int((st["cre"] == "reference").sum()),
                         "ref_mean_umis_log1p_summary": float(fcs[t]["ref_mean"].iloc[0]),
                         "n_cre_dropped_absent": len(cre_sets[t - 1]) - len(common), **r})
        dd = boots[3] - boots[1]
        diffs.append({"split": scheme, "cell_type": ct,
                      "slope_T3_minus_T1": rows[-1]["slope_log2fc_per_log2dna"] - rows[-3]["slope_log2fc_per_log2dna"],
                      "ci_lo": float(np.quantile(dd, 0.025)), "ci_hi": float(np.quantile(dd, 0.975)),
                      "boot_frac_le_0": float((dd <= 0).mean())})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def test_b(d, bulk, p_b, rng):
    p = d["mpra_bc"].map(p_b).to_numpy()
    meanD = d.groupby("cell_bc")["D"].first().mean()
    cellD = d.groupby("cell_bc")["D"].first()
    pv = p_b.to_numpy()
    rows = []
    for K in sorted(K_GRID + K_EXTRA):
        lam = K * d["D"].to_numpy() / meanD * p
        f = lam / -np.expm1(-lam)
        assert (f >= 1).all(), "collision factor below 1"
        fc = log2_fc(d.assign(uc=d["u"] / f), "uc")
        # Feasibility: can K_i deliveries even produce the observed D_i distinct barcodes?
        Ki = K * cellD.to_numpy() / meanD
        exp_distinct = np.array([(-np.expm1(-k * pv)).sum() for k in Ki])
        for ct in ["HepG2", "K562"]:
            r, _, _ = stats(fc[fc["cell_type"] == ct], bulk, ct, rng)
            rows.append({"K_mean_deliveries": K, "in_requested_grid": K in K_GRID,
                         "cell_type": ct,
                         "expected_distinct_at_K": float((-np.expm1(-K * pv)).sum()),
                         "max_lambda_at_K": float(K * pv.max()),
                         "max_factor_at_K": float(K * pv.max() / -np.expm1(-K * pv.max())),
                         "frac_cells_Ki_cannot_reach_Di": float((exp_distinct < cellD.to_numpy()).mean()),
                         "frac_obs_factor_gt_1p1": float((f[d["cell_type"].to_numpy() == ct] > 1.1).mean()),
                         **r})
    return pd.DataFrame(rows)


def delivery_floor(D, pv):
    """Smallest Poisson delivery count consistent with D distinct barcodes if every
    delivery were detected: solve sum_b 1 - exp(-K p_b) = D (bisection)."""
    lo, hi = np.zeros(len(D)), np.full(len(D), 1e6)
    assert ((-np.expm1(-hi[:1] * pv)).sum() > D.max()), "upper bracket too small"
    for _ in range(80):
        mid = (lo + hi) / 2
        f = np.array([(-np.expm1(-m * pv)).sum() for m in mid])
        lo, hi = np.where(f < D, mid, lo), np.where(f < D, hi, mid)
    assert (hi >= D - 1e-6).all(), "delivery floor below distinct count"
    return hi


def test_b_floor(d, bulk, p_b, rng):
    """Variant of Test B that respects each cell's observed D_i: K_i = c * floor_i,
    floor_i the delivery count that yields D_i distinct barcodes with no undetected
    deliveries. c = 1 is the least collision correction the data allow; c > 1
    adds deliveries that left zero UMIs (c = 1 / detection probability)."""
    pv = p_b.to_numpy()
    uD = np.unique(d["D"].to_numpy())
    floor = pd.Series(delivery_floor(uD.astype(float), pv), index=uD)
    fl = d["D"].map(floor).to_numpy()
    p = d["mpra_bc"].map(p_b).to_numpy()
    cellfl = d.groupby("cell_bc")["D"].first().map(floor)
    rows = []
    for c in C_GRID:
        lam = c * fl * p
        f = lam / -np.expm1(-lam)
        fc = log2_fc(d.assign(uc=d["u"] / f), "uc")
        for ct in ["HepG2", "K562"]:
            r, _, _ = stats(fc[fc["cell_type"] == ct], bulk, ct, rng)
            rows.append({"c_detection_inflation": c, "cell_type": ct,
                         "mean_K_i_over_cells": float(c * cellfl.mean()),
                         "median_K_i_over_cells": float(c * cellfl.median()),
                         "frac_obs_factor_gt_1p1": float((f[d["cell_type"].to_numpy() == ct] > 1.1).mean()),
                         **r})
    return pd.DataFrame(rows)


def k_anchor(d):
    """Rough K from UMI zeros: fit a zero-truncated Poisson to UMIs per observed
    barcode; detection = 1 - exp(-mu); K ~ mean(D) / detection. Collisions inflate
    the mean and overdispersion hides zeros, so both push this estimate low."""
    rows = []
    for ct, sub in d.groupby("cell_type"):
        mbar = sub["u"].mean()
        mu = brentq(lambda m: m / -np.expm1(-m) - mbar, 1e-6, 50)
        det = -np.expm1(-mu)
        meanD = sub.groupby("cell_bc")["D"].first().mean()
        rows.append({"cell_type": ct, "mean_umis_per_obs": mbar, "ztp_mu": mu,
                     "detection_prob": det, "mean_D": meanD, "K_anchor": meanD / det})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = load()
    p_b, bulk = load_dna(d)
    reproduce(d).to_csv(OUT / "yin_collision_volcano_repro.tsv", sep="\t", index=False)

    base = log2_fc(d)
    brows = []
    for ct in ["HepG2", "K562"]:
        r, _, _ = stats(base[base["cell_type"] == ct], bulk, ct, rng)
        brows.append({"cell_type": ct, "quantity": "scMPRA log2 FC (all cells, uncorrected)", **r})
        cres = base.loc[base["cell_type"] == ct, "cre_id"]
        bb = bulk.loc[cres]
        bf = pd.DataFrame({"cre_id": cres.to_numpy(), "log2_fc": bb[f"bulk_log2_act_{ct}"].to_numpy()})
        r, _, _ = stats(bf, bulk, ct, rng)
        brows.append({"cell_type": ct, "quantity": "bulk log2(RNA/DNA), same CREs", **r})
    bulk_tab = pd.DataFrame(brows)
    bulk_tab.to_csv(OUT / "yin_collision_volcano_bulk.tsv", sep="\t", index=False)

    ta, tdiff = test_a(d, bulk, rng)
    ta.to_csv(OUT / "yin_collision_volcano_tertiles.tsv", sep="\t", index=False)
    tdiff.to_csv(OUT / "yin_collision_volcano_tertile_diff.tsv", sep="\t", index=False)
    tb = test_b(d, bulk, p_b, rng)
    tb.to_csv(OUT / "yin_collision_volcano_kgrid.tsv", sep="\t", index=False)
    tf = test_b_floor(d, bulk, p_b, rng)
    tf.to_csv(OUT / "yin_collision_volcano_kfloor.tsv", sep="\t", index=False)
    ka = k_anchor(d)
    ka.to_csv(OUT / "yin_collision_volcano_kanchor.tsv", sep="\t", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(bulk_tab, ta, tdiff, tb, tf, ka, sep="\n\n")


if __name__ == "__main__":
    main()
