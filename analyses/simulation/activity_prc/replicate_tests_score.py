#!/usr/bin/env python3
"""Score the replicate-aware activity tests on the 5x5 simulations.

For every simulated experiment of a family (canonical, replicate SD 0, or
<dataset>-repsd<sd>), runs scMPRAforge.replicate_tests on its counts and
scores each test against the ground truth, as replicate_effect_fpr.py does for
the cell-level tests: false-positive rate at raw p < ALPHA on true nulls
(activity equal to the reference in that cell type), true-positive rate
(power) at raw p < ALPHA on the rest, and AUROC with 1 - p as the score.

Tests:
  pbmod         moderated paired pseudobulk over biological replicates
                (needs >= 2; not run for Yin et al.)
  cell          pooled log fold change, cell-clustered variance (tau_ext 0)
  robust<tau>   the same plus tau_ext^2 / R, for each tau_ext in TAU_EXT

Zeros are kept for Lalanne et al. and Zhao et al. (with-reporter condition,
as in the MWU runs) and dropped for Yin et al. (no reporter).

    python replicate_tests_score.py <name> [<name> ...]
        -> replicate_effect/output/<name>_replicate_tests.tsv
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import scMPRAforge as scm
from scMPRAforge.replicate_tests import moderated_pseudobulk, replicate_robust

SIM_ROOT = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/simulated")
OUT = Path(__file__).resolve().parent / "replicate_effect" / "output"
N_GT_DRAWS, N_SIMS = 5, 5
ALPHA = 0.05
TAU_EXT = (0.05, 0.2)
NULL_TOL = 1e-9


def bio_groups(ds, rep_ids):
    if ds == "shendure":                      # lanes A1, A2 -> replicate A
        return {r: re.sub(r"\d+$", "", r) for r in rep_ids}
    return {r: r for r in rep_ids}


def auroc(score, label):
    """Mann-Whitney AUROC of score for label True vs False, ties averaged."""
    r = stats.rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    assert n1 and n0, "AUROC needs both classes"
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def score(name):
    ds = name.split("-")[0]
    rows = []
    for gt in range(N_GT_DRAWS):
        simdir = SIM_ROOT / f"{name}_5x5_activity_gt{gt}"
        truth = pd.read_csv(simdir / "ground_truth.tsv.gz", sep="\t", index_col=0)
        ref = truth[truth.cre_id == "reference"].set_index("cell_type")["mu"]
        truth = truth[truth.cre_id != "reference"].copy()
        truth["null"] = np.abs(truth.mu / truth.cell_type.map(ref) - 1) < NULL_TOL
        assert truth["null"].notna().all() and 0.5 < truth["null"].mean() < 0.9, \
            f"{name} gt{gt}: null fraction {truth['null'].mean():.3f}"
        for idx in range(N_SIMS):
            d = scm.scMPRA_data.from_parquet(simdir / "simulated_scmpra" / f"{idx}.scmpra").data
            if hasattr(d, "compute"):
                d = d.compute()
            d = d[["rep_id", "cell_bc", "cell_type", "cre_id", "mpra_umis"]].copy()
            if ds == "seelig":
                d = d[d.mpra_umis > 0]
            reps = sorted(d.rep_id.astype(str).unique())
            g = bio_groups(ds, reps)
            results = {"cell": replicate_robust(d, 0.0, g)}
            for t in TAU_EXT:
                results[f"robust{t}"] = replicate_robust(d, t, g)
            if len(set(g.values())) >= 2:
                results["pbmod"] = moderated_pseudobulk(d, g)
            for test, res in results.items():
                m = res.merge(truth[["cell_type", "cre_id", "null"]], on=["cell_type", "cre_id"],
                              how="inner", validate="1:1")
                assert len(m) > 0.5 * len(res), f"{name} gt{gt} {test}: truth merge lost rows"
                rows.append({"name": name, "gt_draw": gt, "replicate": idx, "test": test,
                             "n_null": int(m["null"].sum()), "n_tests": len(m),
                             "fpr": float((m.loc[m["null"], "p_value"] < ALPHA).mean()),
                             "tpr": float((m.loc[~m["null"], "p_value"] < ALPHA).mean()),
                             "auroc": float(auroc(1 - m.p_value.to_numpy(), ~m["null"].to_numpy()))})
        print(f"{name} gt{gt} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = sys.argv[1:]
    assert names, "give at least one simulation family name"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        t = score(name)
        t.to_csv(OUT / f"{name}_replicate_tests.tsv", sep="\t", index=False)
        print(t.groupby("test")[["fpr", "tpr", "auroc"]].median().round(3).to_string(), flush=True)
