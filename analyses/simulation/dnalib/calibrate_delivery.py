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
(fitted under the uniform-library MOI prior) and the calibrated delivery. Each
parameter is solved by bisection with the other two held, cycling until all
three observables match; common random numbers keep the objective
deterministic.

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
N_CYCLES = 8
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
        rng = np.random.default_rng(seed)
        r = 1.0 / alpha
        k = rng.negative_binomial(r, r / (r + moi), size=self.cell_ct.size)
        cell = np.repeat(np.arange(self.cell_ct.size), k)
        bc = rng.choice(self.B, size=cell.size, p=self.p)
        m = s * self.mu[bc, self.cell_ct[cell]]
        umi = rng.negative_binomial(self.theta, self.theta / (self.theta + m))
        key = cell.astype(np.int64) * self.B + bc
        uk, inv = np.unique(key, return_inverse=True)
        summed = np.bincount(inv, weights=umi)
        seen = summed > 0
        d = np.bincount((uk[seen] // self.B).astype(np.int64), minlength=self.cell_ct.size)
        return {
            "k": k, "d": d,
            "mean_d": float(d.mean()), "sd_d": float(d.std(ddof=1)),
            "mean_umi": float(summed[seen].mean()),
            "true_rate": 1.0 - uk.size / cell.size,
            "n_barcodes_observed": int(np.unique(uk[seen] % self.B).size),
            "mean_d_by_ct": {ct: float(d[self.cell_ct == j].mean()) for j, ct in enumerate(self.cell_types)},
        }


def bisect(f, target, lo, hi, n=30, log=True):
    """Solve f(x) = target for f increasing on [lo, hi]."""
    flo, fhi = f(lo), f(hi)
    while fhi < target:
        hi, fhi = hi * 2.0, f(hi * 2.0)
    while flo > target:
        lo, flo = lo / 2.0, f(lo / 2.0)
    for _ in range(n):
        mid = np.sqrt(lo * hi) if log else 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi) if log else 0.5 * (lo + hi)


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

    moi, alpha, s = obs["mean_d"], 2.58, 1.0     # start at the current fit
    log = []
    for cycle in range(N_CYCLES):
        s = bisect(lambda x: fw.run(moi, alpha, x)["mean_umi"], obs["mean_umi"], s / 4, s * 4)
        moi = bisect(lambda x: fw.run(x, alpha, s)["mean_d"], obs["mean_d"], moi / 4, moi * 4)
        alpha = bisect(lambda x: fw.run(moi, x, s)["sd_d"], obs["sd_d"], alpha / 4, alpha * 4)
        res = fw.run(moi, alpha, s)
        row = {"cycle": cycle, "moi": moi, "alpha": alpha, "s": s,
               "mean_d": res["mean_d"], "sd_d": res["sd_d"], "mean_umi": res["mean_umi"]}
        log.append(row)
        print({k: round(v, 5) for k, v in row.items()}, flush=True)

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
