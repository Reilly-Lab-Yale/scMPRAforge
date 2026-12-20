#!/usr/bin/env python3
"""Does barcode-abundance skew bias the occupancy collision estimator?

The estimator (Methods, Barcode collisions; collision_estimator.py) assumes
all B library barcodes are equally likely, and collision_estimator.py
validates it only on uniform libraries. Skew raises the true collision rate
for a given number of distinct barcodes per cell, so the estimator should
undershoot. This measures by how much, per published dataset:

  1. relative abundance of each MPRA barcode = number of distinct cells it
     was observed in (Lalanne et al.: every row, including reporter-only rows
     with zero MPRA UMIs, so delivery is counted regardless of expression;
     Zhao et al., Yin et al.: rows with MPRA UMIs > 0)
  2. simulate deliveries at the dataset's fitted transfection model and total
     cell count, drawing barcodes with those skewed probabilities, and again
     uniformly over the same B barcodes
  3. compare the true collision rate (1 - distinct (cell, barcode) / deliveries)
     with the occupancy estimate (1 - sum D_i / sum K_hat_i)

Observed cell counts also reflect expression and detection, so the empirical
skew overstates library skew where expression gates detection (Zhao, Yin):
the undershoot reported there is an upper bound.

    python collision_skew.py        -> collision_skew.tsv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import scMPRAforge as scm

DATA = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new")
DATASETS = {
    "shendure": (DATA / "shendure" / "shendure_processed.tsv", scm.SHENDURE_BOUNDS, False),
    "cohen": (DATA / "cohen" / "retina_single_counting_u6.tsv", scm.COHEN_BOUNDS, True),
    "seelig": (DATA / "seelig" / "seelig_scmpra_umiwise.tsv.gz", scm.SEELIG_BOUNDS, True),
}
N_REPS = 5
SEED = 20261219
OUT = Path(__file__).resolve().parent / "collision_skew.tsv"


def abundances(path, nonzero_only):
    cols = ["mpra_bc", "cell_bc", "umis_mpra_bc"]
    parts = []
    for ch in pd.read_csv(path, sep="\t", comment="#", usecols=cols, chunksize=5_000_000):
        if nonzero_only:
            ch = ch[pd.to_numeric(ch["umis_mpra_bc"], errors="coerce") > 0]
        parts.append(ch[["mpra_bc", "cell_bc"]].drop_duplicates())
    d = pd.concat(parts).drop_duplicates()
    w = d.groupby("mpra_bc").size().to_numpy(dtype=float)
    assert (w > 0).all() and len(w) > 1, f"{path}: degenerate abundances"
    return w


def collisions(per_cell, bc):
    """True and occupancy-estimated collision rate for one simulated replicate."""
    cell = np.repeat(np.arange(per_cell.size, dtype=np.int64), per_cell)
    assert cell.size == bc.size
    pairs = np.unique(cell * (bc.max() + 1) + bc)
    true_c = 1.0 - pairs.size / bc.size
    d_i = np.bincount(pairs // (bc.max() + 1), minlength=per_cell.size).astype(float)
    b = float(np.unique(bc).size)          # B as the estimator sees it
    with np.errstate(divide="ignore"):
        k_hat = np.log1p(-d_i / b) / np.log1p(-1.0 / b)
    assert np.isfinite(k_hat).all(), "a cell saw every barcode; estimator undefined"
    est_c = 1.0 - d_i.sum() / k_hat.sum()
    return true_c, est_c


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for ds, (path, bounds, nonzero_only) in DATASETS.items():
        w = abundances(path, nonzero_only)
        p = w / w.sum()
        n_cells = int(bounds.cells_per_cell_type.sum())
        cv = float(w.std() / w.mean())
        for rep in range(N_REPS):
            per_cell = bounds.transfection_model.draw_nb(n_cells, rng=rng).astype(np.int64)
            n = int(per_cell.sum())
            for lib, bc in (("skewed", rng.choice(w.size, size=n, p=p)),
                            ("uniform", rng.integers(0, w.size, size=n))):
                t, e = collisions(per_cell, bc)
                rows.append({"dataset": ds, "library": lib, "rep": rep, "n_barcodes": w.size,
                             "abundance_cv": cv, "n_cells": n_cells, "deliveries": n,
                             "true_collision": t, "estimated_collision": e})
                print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT, sep="\t", index=False)
    s = t.groupby(["dataset", "library"])[["abundance_cv", "true_collision", "estimated_collision"]].median()
    s["estimate_over_true"] = s["estimated_collision"] / s["true_collision"]
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
