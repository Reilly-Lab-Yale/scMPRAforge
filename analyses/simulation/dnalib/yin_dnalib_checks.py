"""
Two readouts that connect the Yin et al. benchmark to the raw MWU volcano.

1. Realism: in the 5x5 sims, MWU log2 fold change of each CRE against the
   reference (the volcano's analysis), regressed on log2 library abundance of
   that CRE. Activities are shuffled independently of abundance, so among true
   nulls any slope is collision bias. The real volcano's slope against log2
   DNA is 0.047 (HepG2) and 0.034 (K562); a faithful simulation reproduces it.
2. False-positive rate by library abundance: share of true-null tests with
   raw p < ALPHA, per abundance quintile (within each simulated dataset), from
   the null calibration sims (every CRE null) and the 5x5 true nulls.

Run for the default sims (seelig, half-normal abundances) and yin-dnalib (DNA
abundances, calibrated delivery) side by side. Reads result TSVs only; no dask.

Writes output/yin-dnalib_realism_slope.tsv (one row per simulated dataset x
cell type x subset), output/yin-dnalib_fpr_by_abundance.tsv, and prints the
medians.

Usage: python yin_dnalib_checks.py [--runs seelig yin-dnalib]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SIM_ROOT = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/simulated")
OUT = Path(__file__).resolve().parent / "output"
N_GT, N_REP = 5, 5
ALPHA = 0.05
CT_LABEL = {"reference": "HepG2", "ct_1": "K562", "HepG2": "HepG2", "K562": "K562"}
REAL_SLOPE = {"HepG2": 0.047, "K562": 0.034}
FIVE_BY_FIVE = {"seelig": "seelig_5x5_activity", "yin-dnalib": "yin-dnalib_5x5_activity"}
CAL_DIR = {"yin-dnalib": "yin-dnalib_cal"}       # default-run cal sims are no longer on disk
CAL_TESTS = {"ttest": "ttest_deflated", "mwu": "mwu_deflated"}
FIVE_TESTS = ("mwu", "ttest", "ks")


def cre_abundance(lib_path):
    lib = pd.read_csv(lib_path, sep="\t", index_col=0)
    assert abs(lib["abundance"].sum() - 1.0) < 1e-6, f"{lib_path}: abundances sum to {lib['abundance'].sum()}"
    return lib.groupby("cre_id")["abundance"].sum()


def load_results(path, abund):
    r = pd.read_csv(path, sep="\t")
    n = len(r)
    r = r.merge(abund.rename("abundance"), left_on="comparison_CRE", right_index=True, how="left")
    assert len(r) == n, f"{path}: abundance merge changed rows {n} -> {len(r)}"
    assert r["abundance"].notna().all(), f"{path}: CRE without a library abundance"
    r["cell_type"] = r["comparison_cell_type"].map(CT_LABEL)
    assert r["cell_type"].notna().all(), f"{path}: unknown cell type labels {set(r['comparison_cell_type'])}"
    return r


def five_by_five(run):
    slopes, nulls = [], []
    for gt in range(N_GT):
        s = SIM_ROOT / f"{FIVE_BY_FIVE[run]}_gt{gt}"
        truth = pd.read_csv(s / "ground_truth.tsv.gz", sep="\t", index_col=0)
        ref_mu = truth[truth["cre_id"] == "reference"].set_index("cell_type")["mu"]
        truth["is_null"] = np.isclose(truth["mu"], truth["cell_type"].map(ref_mu))
        truth = truth.set_index(["cre_id", "cell_type"])["is_null"]
        for rep in range(N_REP):
            abund = cre_abundance(s / "libraries" / f"{rep}.tsv.gz")
            for test in FIVE_TESTS:
                path = s / "tests" / "hs_all_ct" / test / f"{rep}_results.tsv"
                if not path.exists():
                    continue
                r = load_results(path, abund)
                key = pd.MultiIndex.from_arrays([r["comparison_CRE"], r["comparison_cell_type"]])
                r["is_null"] = truth.reindex(key).to_numpy()
                assert r["is_null"].notna().all(), f"{path}: hypothesis without ground truth"
                r["is_null"] = r["is_null"].astype(bool)
                nulls.append(r[r["is_null"]].assign(run=run, source="5x5", test=test, gt=gt, rep=rep))
                if test != "mwu":
                    continue
                for ct, g in r.groupby("cell_type"):
                    for subset, h in (("all", g), ("null", g[g["is_null"]])):
                        h = h[np.isfinite(np.log2(h["fold_change"]))]
                        x, y = np.log2(h["abundance"]), np.log2(h["fold_change"])
                        slopes.append({"run": run, "gt": gt, "rep": rep, "cell_type": ct, "subset": subset,
                                       "n_cre": len(h), "slope_log2fc_per_log2abundance": np.polyfit(x, y, 1)[0],
                                       "spearman_rho": spearmanr(x, y)[0]})
    return pd.DataFrame(slopes), (pd.concat(nulls) if nulls else pd.DataFrame())


def calibration(run):
    if run not in CAL_DIR:
        return pd.DataFrame()
    rows = []
    for ct_dir in sorted((SIM_ROOT / CAL_DIR[run]).iterdir()):
        for sim in sorted(ct_dir.iterdir()):
            for rep in range(N_REP):
                lib = sim / "libraries" / f"{rep}.tsv.gz"
                if not lib.exists():
                    continue
                abund = cre_abundance(lib)
                for test, sub in CAL_TESTS.items():
                    path = sim / "tests" / "hs_all_ct" / sub / f"{rep}_results.tsv"
                    if path.exists():
                        rows.append(load_results(path, abund).assign(run=run, source="null_cal", test=test,
                                                                    gt=sim.name, rep=rep))
    return pd.concat(rows) if rows else pd.DataFrame()


def fpr_by_abundance(nulls):
    nulls = nulls[nulls["p_value"].notna()].copy()
    keys = ["run", "source", "test", "gt", "rep", "cell_type"]
    nulls["abundance_quintile"] = nulls.groupby(keys)["abundance"].transform(
        lambda a: pd.qcut(a.rank(method="first"), 5, labels=False) + 1)
    nulls["reject"] = nulls["p_value"] < ALPHA
    per = nulls.groupby(keys + ["abundance_quintile"])["reject"].mean().rename("fpr").reset_index()
    out = (per.groupby(["run", "source", "test", "cell_type", "abundance_quintile"])["fpr"]
              .agg(fpr_median="median", fpr_q25=lambda s: s.quantile(0.25), fpr_q75=lambda s: s.quantile(0.75),
                   n_datasets="size").reset_index())
    pooled = (nulls.groupby(["run", "source", "test", "cell_type"])["reject"].mean()
                   .rename("fpr_pooled").reset_index())
    return out.merge(pooled, on=["run", "source", "test", "cell_type"], how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["seelig", "yin-dnalib"])
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    slopes, nulls = [], []
    for run in a.runs:
        if not (SIM_ROOT / f"{FIVE_BY_FIVE[run]}_gt0").exists():
            print(f"{run}: no 5x5 sims on disk, skipped")
            continue
        s, n = five_by_five(run)
        slopes.append(s); nulls.append(n); nulls.append(calibration(run))
    slopes = pd.concat(slopes, ignore_index=True)
    slopes.to_csv(OUT / "yin-dnalib_realism_slope.tsv", sep="\t", index=False)
    med = (slopes.groupby(["run", "subset", "cell_type"])["slope_log2fc_per_log2abundance"]
                 .agg(["median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "size"]))
    med.columns = ["median", "q25", "q75", "n_datasets"]
    print("MWU log2 FC slope per doubling of library abundance (real volcano: HepG2 0.047, K562 0.034):")
    print(med.round(4).to_string())
    fpr = fpr_by_abundance(pd.concat([n for n in nulls if len(n)], ignore_index=True))
    fpr.to_csv(OUT / "yin-dnalib_fpr_by_abundance.tsv", sep="\t", index=False)
    print("\nFalse-positive rate (raw p < 0.05) on true nulls, by library-abundance quintile (1 = rarest):")
    print(fpr.pivot_table(index=["run", "source", "test", "cell_type"], columns="abundance_quintile",
                          values="fpr_median").round(3).to_string())


if __name__ == "__main__":
    main()
