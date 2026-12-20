"""
Fit the copy-number model (copy_fit.py) to Yin et al.'s scMPRA data and test
whether it removes the library-abundance bias seen in the MWU volcano.

Fits are named yin-copyfit-<mode>[-dmax<N>], where mode is the copy model
(indep, shared, single) and dmax the cap on distinct barcodes per cell (cells
above it dropped whole). For each fit:

    output/<name>_activities.tsv  per (CRE, cell type): log mu, SE, log2 FC vs
                                  the pooled negative controls, Wald z and p
    output/<name>_cells.tsv       fitted deliveries K per cell
and one summary row per fit in output/yin-copyfit_summary.tsv: log-likelihood,
theta, deliveries per cell, and per cell type the OLS slope and Spearman rho of
log2 FC against log2 library DNA (the MWU volcano's are 0.047 HepG2, 0.034
K562), the top-decile minus middle (40-60%) DNA median log2 FC gap, and the
DNA coefficient adjusted for bulk MPRA activity (GEO log2 RNA/DNA). Slopes use
CREs with at least MIN_OBS observations in that cell type.

Usage:
    python fit_yin.py --modes indep shared single [--max-distinct N]
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import copy_fit as cf

REPO = HERE.parents[2]
TSV = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/seelig/seelig_scmpra_umiwise.tsv.gz")
TSV_MD5 = "746c141d389bf8f09fb7d02c1e39d9f6"     # Bouchet copy
DNA_CSV = REPO / "analyses/preprocessing/seelig/data/GSE269036_R1-MPRA_processed_data.csv.gz"
sys.path.insert(0, str(REPO / "analyses/simulation/dnalib"))
from calibrate_delivery import NEG_CONTROLS   # noqa: E402

MIN_OBS = 10
OUT = HERE / "output"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bulk_activity():
    g = pd.read_csv(DNA_CSV).set_index("enhancer_sequence")
    out = pd.DataFrame({"log2_dna": np.log2(g["R1-MPRA_DNA"].astype(float))})
    for ct in ("HepG2", "K562"):
        rna = g[[f"R1-MPRA_{ct}_replicate1", f"R1-MPRA_{ct}_replicate2"]].mean(axis=1)
        out[f"bulk_{ct}"] = np.log2(rna / g["R1-MPRA_DNA"])
    assert np.isfinite(out.to_numpy()).all(), "non-finite bulk activity"
    return out


def dna_slopes(act, bulk):
    rows = {}
    for ct, s in act.groupby("cell_type"):
        s = s[(s["n_obs"] >= MIN_OBS) & np.isfinite(s["log2_fc"]) & ~s["at_lower_bound"]]
        m = s.merge(bulk, left_on="cre_id", right_index=True, how="inner")
        assert len(m) == len(s), f"DNA merge lost CREs: {len(s)} -> {len(m)}"
        x, y, a = m["log2_dna"].to_numpy(), m["log2_fc"].to_numpy(), m[f"bulk_{ct}"].to_numpy()
        q = np.quantile(x, [0.4, 0.6, 0.9])
        X = np.column_stack([np.ones(x.size), x, a])
        rows.update({
            f"n_cre_{ct}": int(x.size),
            f"slope_{ct}": float(np.polyfit(x, y, 1)[0]),
            f"rho_{ct}": float(spearmanr(x, y)[0]),
            f"gap_top_mid_{ct}": float(np.median(y[x >= q[2]]) - np.median(y[(x >= q[0]) & (x < q[1])])),
            f"slope_adj_bulk_{ct}": float(np.linalg.lstsq(X, y, rcond=None)[0][1]),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["indep", "shared", "single"])
    ap.add_argument("--max-distinct", type=int, default=None)
    ap.add_argument("--fix-theta", type=float, default=None,
                    help="hold theta at this value instead of fitting it")
    a = ap.parse_args()

    got = md5(TSV)
    assert got == TSV_MD5, f"UMI table md5 {got} != Bouchet copy {TSV_MD5}; local /nfs copy is stale"
    data = cf.load_yin(TSV, DNA_CSV, NEG_CONTROLS, max_distinct=a.max_distinct)
    print(f"Yin et al.: {data.obs_y.size} observed pairs, {data.n_cells} cells, "
          f"{data.n_param} activity parameters x {data.n_ct} cell types", flush=True)
    bulk = bulk_activity()
    OUT.mkdir(exist_ok=True)

    summary_path = OUT / "yin-copyfit_summary.tsv"
    summary = pd.read_csv(summary_path, sep="\t") if summary_path.exists() else pd.DataFrame()
    for mode in a.modes:
        name = (f"yin-copyfit-{mode}" + (f"-dmax{a.max_distinct}" if a.max_distinct else "")
                + (f"-theta{a.fix_theta:g}" if a.fix_theta is not None else ""))
        print(f"--- {name} ---", flush=True)
        t0 = time.time()
        if a.fix_theta is None:
            f = cf.CopyFit(data, mode).fit()
        else:
            f = cf.CopyFit(data, mode, theta=a.fix_theta, fit_theta=False).fit()
        act = f.activities()
        act.to_csv(OUT / f"{name}_activities.tsv", sep="\t", index=False)
        k = np.exp(f.log_k)
        pd.DataFrame({"cell_type": np.array(data.cell_type_names)[data.cell_type],
                      "distinct_barcodes": data.distinct_per_cell(), "k_fit": k}
                     ).to_csv(OUT / f"{name}_cells.tsv", sep="\t", index=False)
        row = {"name": name, "mode": mode, "max_distinct": a.max_distinct or "",
               "theta_fixed": a.fix_theta if a.fix_theta is not None else "", "n_cells": data.n_cells,
               "n_obs": int(data.obs_y.size), "loglik": f.loglik, "theta": f.theta,
               "converged": f.converged, "n_cycles": f.n_cycles, "seconds": round(time.time() - t0, 1),
               "k_mean": float(k.mean()), "k_median": float(np.median(k)),
               "k_over_distinct_median": float(np.median(k / data.distinct_per_cell())),
               "mu_reference_HepG2": float(np.exp(f.log_mu[0, data.cell_type_names.index("HepG2")])),
               "mu_reference_K562": float(np.exp(f.log_mu[0, data.cell_type_names.index("K562")])),
               **dna_slopes(act, bulk)}
        print({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
        summary = pd.concat([summary[summary.get("name", pd.Series(dtype=str)) != name] if len(summary) else summary,
                             pd.DataFrame([row])], ignore_index=True)
        summary.to_csv(summary_path, sep="\t", index=False)
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
