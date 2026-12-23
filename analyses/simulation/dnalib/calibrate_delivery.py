"""
Calibrate yin-dnalib delivery so that simulated cells reproduce Yin et al.'s
observed data.

Forward model, the simulator's own (de_novo_simulation): each cell receives
K ~ NB(moi, alpha) deliveries; each delivery carries barcode b with
probability p_b (DNA share / 5, yin_dnalib); each delivery yields
NB(s * mu[cre, cell type], theta) UMIs; repeats of one barcode in one cell sum;
a (cell, barcode) is observed iff its summed UMIs are positive (no reporter).

mu comes from the canonical Yin et al. ortho (seelig_cm_moib_nb_phantom), theta
from SEELIG_BOUNDS. Three parameters, three observables from the real data:

    moi    mean deliveries per cell      <- mean distinct barcodes per cell
    alpha  delivery NB2 dispersion       <- SD of distinct barcodes per cell
    s      activity scale                <- mean UMIs per observed barcode

The activity scale absorbs any mismatch between the ortho's per-delivery means
(fitted under the uniform-library MOI prior) and the calibrated delivery. The
three parameters are solved jointly (least squares on relative error, in log
parameters), since each observable moves with all three; common random numbers
keep the objective deterministic. Simulated statistics are taken over cells
with at least one observed barcode, because only those cells appear in the
real data.

Reported for the calibrated model: the uniform occupancy estimate on simulated
cells (the real data's reads 7.6%), the DNA-weighted estimate, and the true
collision rate (repeat deliveries / all deliveries).

Writes output/yin-dnalib_calibration.json and output/yin-dnalib_calibration_log.tsv.
Runs on CPU; needs a dask client only to load the ortho.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yin_dnalib as ydl

DATA_ROOT = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/seelig")
TSV = DATA_ROOT / "seelig_scmpra_umiwise.tsv.gz"
ORTHO_NAME = "seelig_cm_moib_nb_phantom"
NEG_CONTROLS = [
    "AACGCCCTCCACGGATGGGCCGGCCAATAAGAAGCGTTAGCGGACTCATGCGTTACGCGCCTCCGAGTTATGGGGGGGGAGGCGCGTATCTCGTGGAGAAGAAGCGATGTAACGCTTGGGCGATAAGCTTATAAGGAAGATATTT",
    "CCCTCGGAGTTAATAAGATACGCGGATCGATATCGGCTTGAAGAAGCGTATCTTATCTTCAGATGGGGATGTCGCGCATCCACCCAGTGGGCACCGCCGCTATAGAAGGGTGATAACGCTTCTCAGCCTTCAGGCTCTGGGTCTT",
]
REFERENCE_CELL_TYPE = "HepG2"   # SEELIG_BOUNDS names HepG2 "reference"
SEED = 20261219
OUT = HERE / "output"


def real_observables():
    df = pd.read_csv(TSV, sep="\t")
    n = len(df)
    assert not df.duplicated(["rep_id", "cell_bc", "mpra_bc"]).any(), "TSV not one row per (cell, barcode)"
    assert (df["umis_mpra_bc"] > 0).all(), "TSV holds zero-UMI rows; observables assume positive counts only"
    per_cell = df.groupby(["rep_id", "cell_bc"]).agg(d=("mpra_bc", "nunique"), cell_type=("cell_type", "first"))
    assert df.groupby(["rep_id", "cell_bc"])["cell_type"].nunique().max() == 1, "cell with two cell types"
    obs = {
        "mean_d": float(per_cell["d"].mean()),
        "sd_d": float(per_cell["d"].std()),
        "median_d": float(per_cell["d"].median()),
        "frac_d1": float((per_cell["d"] == 1).mean()),
        "n_cells": int(len(per_cell)),
        "mean_umi": float(df["umis_mpra_bc"].mean()),
        "n_barcodes_observed": int(df["mpra_bc"].nunique()),
        "n_rows": n,
    }
    for ct, g in per_cell.groupby("cell_type"):
        obs[f"mean_d_{ct}"] = float(g["d"].mean())
    obs["uniform_rate"] = uniform_rate(per_cell["d"].to_numpy(), obs["n_barcodes_observed"])
    cells = per_cell["cell_type"].value_counts().to_dict()
    bc_cre = df.drop_duplicates("mpra_bc").set_index("mpra_bc")["cre_id"]
    return obs, cells, bc_cre


def uniform_rate(d, b):
    from scMPRAforge.utils import collision_rate
    return collision_rate(d, b)


def ortho_mu():
    """Per-delivery mean mu per (cre_id, cell type) from the canonical ortho,
    with the ortho's cell-type labels mapped back to the TSV's."""
    import scMPRAforge as scm
    from dask.distributed import Client, LocalCluster

    with LocalCluster(n_workers=1, threads_per_worker=2, processes=False) as cluster, Client(cluster) as client:
        orth = scm.ortho.load(client, DATA_ROOT, ORTHO_NAME)
        orth.compute_model_qc()
        parts = []
        for key, qc in orth.by_cell_qc.items():
            d = qc["dat"].reset_index()[["cre_id", "mu"]].copy()
            d["cell_type"] = REFERENCE_CELL_TYPE if key == "reference" else key
            parts.append(d)
    mu = pd.concat(parts, ignore_index=True)
    mu["cre_id"] = mu["cre_id"].astype(str)
    mu["mu"] = mu["mu"].astype(float)
    assert not mu.duplicated(["cre_id", "cell_type"]).any(), "duplicate (cre, cell type) in ortho mu"
    assert (mu["mu"] > 0).all(), "non-positive ortho mu"
    return mu, float(scm.SEELIG_BOUNDS.theta)


class Forward:
    """Vectorised forward model over the real library, real cell counts."""

    def __init__(self, cells, mu, theta):
        dna = ydl.dna_per_cre()
        self.cell_types = sorted(cells)
        self.n_cells = np.array([cells[c] for c in self.cell_types])
        self.cell_ct = np.repeat(np.arange(len(self.cell_types)), self.n_cells)
        cre = np.repeat(dna["cre_id"].to_numpy(), ydl.BARCODES_PER_CRE)
        p = np.repeat(dna["dna"].to_numpy(float) / ydl.BARCODES_PER_CRE, ydl.BARCODES_PER_CRE)
        self.p = p / p.sum()
        self.B = self.p.size
        self.cdf = np.cumsum(self.p)

        # mu per (barcode, cell type); negative controls take the ortho's pooled "reference"
        lut = mu.set_index(["cre_id", "cell_type"])["mu"]
        self.mu = np.empty((self.B, len(self.cell_types)))
        self.n_missing = {}
        for j, ct in enumerate(self.cell_types):
            key_cre = np.where(np.isin(cre, NEG_CONTROLS), "reference", cre)
            vals = lut.reindex(pd.MultiIndex.from_arrays([key_cre, np.full(self.B, ct)])).to_numpy(dtype=float, copy=True)
            miss = np.isnan(vals)
            # CREs the ortho filtered out (too few observations) take the baseline
            vals[miss] = lut.loc[("reference", ct)]
            self.n_missing[ct] = int(miss.sum() // ydl.BARCODES_PER_CRE)
            self.mu[:, j] = vals
        self.theta = theta

    def run(self, moi, alpha, s, seed=SEED):
        """
        Forward simulation on a counter-based random stream: every random
        number is a hash of (cell, delivery index, purpose, seed). Deliveries
        per cell come from the NB inverse CDF of a fixed per-cell uniform, so
        raising moi appends deliveries to each cell's list and leaves the
        earlier ones (their barcodes and UMIs) unchanged. That keeps the
        observables smooth in the parameters, which the joint solve needs.
        """
        n_cells = self.cell_ct.size
        cell_ids = np.arange(n_cells)
        r = 1.0 / alpha
        k = scipy.stats.nbinom.ppf(_hash_uniform(cell_ids, 0, 1, seed), r, r / (r + moi)).astype(np.int64)
        cell = np.repeat(cell_ids, k)
        j = np.arange(cell.size) - np.repeat(np.cumsum(k) - k, k)      # delivery index within cell
        bc = np.minimum(np.searchsorted(self.cdf, _hash_uniform(cell, j, 2, seed)), self.B - 1)
        m = s * self.mu[bc, self.cell_ct[cell]]
        umi = scipy.stats.nbinom.ppf(_hash_uniform(cell, j, 3, seed), self.theta, self.theta / (self.theta + m))
        key = cell.astype(np.int64) * self.B + bc
        uk, inv = np.unique(key, return_inverse=True)
        summed = np.bincount(inv, weights=umi)
        seen = summed > 0
        d_all = np.bincount((uk[seen] // self.B).astype(np.int64), minlength=n_cells)
        observed = d_all > 0                       # only these cells exist in real data
        d = d_all[observed]
        return {
            "k": k[observed], "d": d,
            "mean_d": float(d.mean()), "sd_d": float(d.std(ddof=1)), "median_d": float(np.median(d)),
            "mean_log_d": float(np.log(d).mean()), "frac_d1": float((d == 1).mean()),
            "mean_umi": float(summed[seen].mean()),
            "true_rate": 1.0 - uk.size / cell.size,
            "n_barcodes_observed": int(np.unique(uk[seen] % self.B).size),
            "n_cells_observed": int(observed.sum()),
            "mean_d_by_ct": {ct: float(d_all[(self.cell_ct == jj) & observed].mean())
                             for jj, ct in enumerate(self.cell_types)},
        }


def _hash_uniform(a, b, purpose, seed):
    """Uniform(0, 1) per element from splitmix64 of (a, b, purpose, seed);
    the same inputs always give the same number."""
    with np.errstate(over="ignore"):
        x = ((np.asarray(a, dtype=np.uint64) << np.uint64(32)) ^ np.asarray(b, dtype=np.uint64)
             ^ np.uint64((purpose * 0x632BE59BD9B4E019 + seed) % (1 << 64)))
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    u = (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    return np.clip(u, 1e-15, 1.0 - 1e-15)


def main():
    from scMPRAforge.utils import collision_rate

    OUT.mkdir(exist_ok=True)
    obs, cells, bc_cre = real_observables()
    print("real:", json.dumps(obs, indent=1), flush=True)
    assert abs(obs["uniform_rate"] - 0.076) < 0.005, f"uniform estimate on real data {obs['uniform_rate']:.4f}, expected ~0.076"

    mu, theta = ortho_mu()
    fw = Forward(cells, mu, theta)
    print(f"cells {cells}; library barcodes {fw.B}; theta {theta:.3f}; "
          f"CREs missing from ortho (set to baseline): {fw.n_missing}", flush=True)

    targets = ("mean_d", "sd_d", "mean_umi")
    log = []

    def residuals(x):
        moi_, alpha_, s_ = np.exp(x)
        res_ = fw.run(moi_, alpha_, s_)
        r = np.array([res_[t] / obs[t] - 1.0 for t in targets])
        log.append({"eval": len(log), "moi": moi_, "alpha": alpha_, "s": s_,
                    **{t: res_[t] for t in targets}, "max_rel_err": float(np.abs(r).max())})
        if len(log) % 10 == 0:
            print({k: round(float(v), 5) for k, v in log[-1].items()}, flush=True)
        return r

    x0 = np.log([obs["mean_d"], 2.58, 1.0])       # start at the current fit
    sol = least_squares(residuals, x0, diff_step=0.02, x_scale=1.0, max_nfev=400,
                        bounds=(np.log([1.0, 1e-2, 1e-3]), np.log([1e5, 1e3, 1e2])))
    moi, alpha, s = np.exp(sol.x)
    print(f"least_squares: status {sol.status} ({sol.message}), {sol.nfev} evaluations", flush=True)

    res = fw.run(moi, alpha, s)
    for k in ("mean_d", "sd_d", "mean_umi"):
        rel = abs(res[k] - obs[k]) / obs[k]
        assert rel < 0.01, f"calibration did not converge on {k}: sim {res[k]:.4f} vs real {obs[k]:.4f}"

    seen_b = res["n_barcodes_observed"]
    cal = {
        "run_name": ydl.RUN_NAME,
        "moi": moi, "alpha": alpha, "activity_scale": s, "theta": theta,
        "current_moi": float(obs["mean_d"]), "current_alpha": 2.58,
        "real": obs,
        "sim": {
            "mean_d": res["mean_d"], "sd_d": res["sd_d"], "mean_umi": res["mean_umi"],
            "median_d": res["median_d"], "frac_d1": res["frac_d1"],
            "n_cells_observed": res["n_cells_observed"],
            "mean_d_by_ct": res["mean_d_by_ct"],
            "n_barcodes_observed": seen_b,
            "uniform_rate_on_observed": collision_rate(res["d"], seen_b),
            "dna_weighted_rate_on_observed": collision_rate(res["d"], fw.B, abundances=fw.p),
            "true_rate_all_deliveries": res["true_rate"],
            "mean_deliveries_per_cell": float(res["k"].mean()),
        },
        "n_cres_missing_from_ortho": fw.n_missing,
        "seed": SEED,
    }
    with open(ydl.CALIBRATION_JSON, "w") as f:
        json.dump(cal, f, indent=1)
    pd.DataFrame(log).to_csv(OUT / f"{ydl.RUN_NAME}_calibration_log.tsv", sep="\t", index=False)
    print(json.dumps(cal, indent=1), flush=True)


if __name__ == "__main__":
    main()
