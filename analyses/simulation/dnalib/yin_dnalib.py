"""
yin-dnalib: Yin et al. simulations with a library whose barcode abundances come
from the R1-MPRA library DNA counts (GEO GSE269036), and whose delivery model is
calibrated so that simulated cells reproduce the observed data
(calibrate_delivery.py).

The default Yin et al. simulations draw barcode abundances from a half-normal
(simulate_library) and deliveries per cell from an NB fitted to the distinct
barcodes observed per cell. That NB undercounts deliveries, because repeats of
one barcode merge and deliveries that yield zero UMIs are invisible without a
transfection reporter. Repeats sum their UMIs (flatten_overtransfection), so
both the library skew and the delivery count set how much collisions inflate
abundant CREs. This module supplies the two replacements:

    make_library(cre_names, reference_pooling)   library table, DNA abundances
    dnalib_bound(bound)                          bounds with calibrated delivery

Each simulated CRE takes the DNA count of a real CRE drawn without replacement,
so library abundance is independent of simulated activity, as activities are
themselves shuffled. The real library has exactly 5 barcodes per CRE; each
barcode gets an equal share of its CRE's DNA count, since GEO reports DNA per
CRE, not per barcode.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN_NAME = "yin-dnalib"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DNA_CSV = REPO / "analyses/preprocessing/seelig/data/GSE269036_R1-MPRA_processed_data.csv.gz"
CALIBRATION_JSON = HERE / "output" / f"{RUN_NAME}_calibration.json"
BARCODES_PER_CRE = 5
N_LIBRARY_CRES = 1346


def dna_per_cre():
    """DNA read count per CRE in the R1-MPRA library: columns cre_id, dna."""
    g = pd.read_csv(DNA_CSV)
    g = g.rename(columns={"enhancer_sequence": "cre_id", "R1-MPRA_DNA": "dna"})[["cre_id", "dna"]]
    assert len(g) == N_LIBRARY_CRES, f"expected {N_LIBRARY_CRES} library CREs, got {len(g)}"
    assert g["cre_id"].is_unique, "duplicate CRE sequences in the DNA table"
    assert (g["dna"] > 0).all(), "a library CRE has zero DNA reads"
    return g


def make_library(cre_names, reference_pooling=1, rng=None):
    """
    Library table in simulate_library's form (cre_id, mpra_bc, abundance),
    abundances from DNA. "reference" pools reference_pooling real CREs' worth
    of barcodes, mirroring simulate_library's reference_pooling.
    """
    from scMPRAforge.utils import generate_barcodes

    rng = np.random.default_rng() if rng is None else rng
    cres = pd.Series(cre_names).astype(str).unique()
    n_src = np.where(cres == "reference", reference_pooling, 1)
    dna = dna_per_cre()["dna"].to_numpy(dtype=float)
    assert n_src.sum() <= dna.size, (
        f"{n_src.sum()} source CREs needed, library has {dna.size}"
    )
    drawn = rng.choice(dna, size=int(n_src.sum()), replace=False)

    owner = np.repeat(cres, n_src)
    lib = pd.DataFrame({"cre_id": np.repeat(owner, BARCODES_PER_CRE),
                        "abundance": np.repeat(drawn / BARCODES_PER_CRE, BARCODES_PER_CRE)})
    lib["mpra_bc"] = generate_barcodes(length=20, count=len(lib))
    lib["abundance"] = lib["abundance"] / lib["abundance"].sum()
    assert lib["mpra_bc"].is_unique, "barcode collision in generated library"
    assert set(lib["cre_id"]) == set(cres), "a CRE received no barcodes"
    assert abs(lib["abundance"].sum() - 1.0) < 1e-9
    return lib[["cre_id", "mpra_bc", "abundance"]]


def calibration():
    """Calibrated delivery parameters written by calibrate_delivery.py."""
    with open(CALIBRATION_JSON) as f:
        return json.load(f)


def dnalib_bound(bound):
    """Copy of bound whose transfection model is the calibrated delivery NB
    (mean moi deliveries per cell, NB2 dispersion alpha), with the baseline
    activity and the activity floor multiplied by the calibrated activity scale,
    so the simulated world reproduces the observed UMIs per barcode."""
    cal = calibration()
    out = bound.copy()
    out.reference_activity = bound.reference_activity * cal["activity_scale"]
    out.min_mpra_umi = bound.min_mpra_umi * cal["activity_scale"]
    tm = copy.deepcopy(out.transfection_model)
    tm.fixed_count = None
    tm.mu_nb = float(cal["moi"])
    tm.alpha_nb = float(cal["alpha"])
    tm.update_alt_nb_param()
    out.transfection_model = tm
    return out
