"""
How much data would per-barcode models lose?

The package fits one model per (CRE, cell type) and drops any group with fewer
than MIN_PTS nonzero observations (ortho_filter). A per-barcode model would
apply the same rule to (MPRA barcode, cell type) groups. For each published
dataset this reports, at both levels, the fraction of groups below MIN_PTS and
the share of the data (nonzero observations, UMIs) those groups hold, i.e. the
data that per-barcode fitting would discard.

A nonzero observation is one (MPRA barcode, cell) row with umis_mpra_bc > 0;
rows with zero MPRA UMIs (reporter-only detections) carry no expression and
are not counted.

    python barcode_sparsity.py        -> output/barcode_sparsity.tsv
"""
from pathlib import Path

import pandas as pd

from scMPRAforge.core import MIN_PTS

DATA = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new")
FILES = {
    "shendure": DATA / "shendure" / "shendure_processed.tsv",
    "cohen": DATA / "cohen" / "retina_single_counting_u6.tsv",
    "seelig": DATA / "seelig" / "seelig_scmpra_umiwise.tsv.gz",
}
COLS = ["cre_id", "cell_type", "mpra_bc", "umis_mpra_bc"]
OUT = Path(__file__).resolve().parent / "output"


def nonzero_rows(path):
    parts = []
    for chunk in pd.read_csv(path, sep="\t", comment="#", usecols=COLS, chunksize=5_000_000):
        chunk = chunk[pd.to_numeric(chunk["umis_mpra_bc"], errors="coerce") > 0]
        parts.append(chunk)
    d = pd.concat(parts, ignore_index=True)
    assert len(d), f"{path}: no nonzero rows"
    assert d[COLS].notna().all().all(), f"{path}: nulls in {COLS}"
    return d


def level(d, key):
    g = d.groupby([key, "cell_type"], observed=True).agg(
        n_obs=("umis_mpra_bc", "size"), umis=("umis_mpra_bc", "sum"))
    low = g["n_obs"] < MIN_PTS
    return {
        "groups": len(g),
        "frac_groups_below": float(low.mean()),
        "frac_obs_lost": float(g.loc[low, "n_obs"].sum() / g["n_obs"].sum()),
        "frac_umis_lost": float(g.loc[low, "umis"].sum() / g["umis"].sum()),
        "median_obs_per_group": float(g["n_obs"].median()),
    }


def main():
    rows = []
    for ds, path in FILES.items():
        d = nonzero_rows(path)
        n_bc_per_cre = d.groupby("cre_id")["mpra_bc"].nunique()
        for lev, key in (("cre", "cre_id"), ("barcode", "mpra_bc")):
            r = {"dataset": ds, "level": lev, "min_pts": MIN_PTS,
                 "nonzero_obs": len(d), "median_bcs_per_cre": float(n_bc_per_cre.median())}
            r.update(level(d, key))
            rows.append(r)
            print(r, flush=True)
    t = pd.DataFrame(rows)
    # A barcode group is a subset of its CRE group, so it can only lose more.
    for ds, g in t.groupby("dataset"):
        cre, bc = g.set_index("level").loc[["cre", "barcode"], "frac_obs_lost"]
        assert bc >= cre - 1e-12, f"{ds}: barcode loss {bc} < CRE loss {cre}"
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / "barcode_sparsity.tsv", sep="\t", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
