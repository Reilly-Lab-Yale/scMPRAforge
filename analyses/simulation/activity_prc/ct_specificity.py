"""
Cell-type-specificity benchmark on the existing 5x5 activity simulations.

The 5x5 ground truth shuffles fitted activities independently per cell type
and sets 70% of (CRE, cell type) entries to the negative-control baseline, so
each pair is active with probability 0.3 independently across cell types. Two
cell types of one CRE then differ with probability 1 - 0.7^2 = 0.51, which is
the prevalence of this benchmark, for any pair of cell types. No new simulation
is needed: this script adds a by-CRE hypothesis set (each CRE, every unordered
pair of cell types) to the same sims and runs the count tests on it. All pairs,
not pairs against one cell type: which cell type a by-CRE model absorbs into
its intercept is a parameterisation, not a biological reference.

Wald needs by-CRE model fits, which the 5x5 sims lack; ct_specificity_wald.py
fits them on a copy and appends Wald to the same TSVs.

Writes, per dataset:
    <ds>/output/<ds>_5x5_ctspec_summary.tsv  auROC/auPRC per test x replicate
    <ds>/output/<ds>_5x5_ctspec_fpr.tsv      raw-p FPR at alpha on true nulls

Usage:
    python ct_specificity.py <dataset>    dataset: shendure, cohen or seelig
"""
import sys
import os
import scMPRAforge as scm
import pandas as pd
from pathlib import Path
from dask.distributed import Client, LocalCluster

SIM_ROOT = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/simulated")
N_GT_DRAWS = 5
N_SIMS_PER_DRAW = 5
HYPOTHESIS_SET = "hs_ct_spec_pairs"
ALPHA = 0.05

# Same reporter and replicate settings as add_counts_tests.py / add_ttest.py,
# so the two benchmarks differ only in the hypothesis set.
DATASETS = {
    "shendure": {"prefix": "shendure_5x5_activity", "has_reporter": True, "has_replicates": True},
    "cohen": {"prefix": "cohen_5x5_activity", "has_reporter": True, "has_replicates": True},
    "seelig": {"prefix": "seelig_5x5_activity", "has_reporter": False, "has_replicates": False},
    # Yin et al. with DNA library abundances and calibrated delivery (analyses/simulation/dnalib)
    "yin-dnalib": {"prefix": "yin-dnalib_5x5_activity", "has_reporter": False, "has_replicates": False},
}


def add_hypotheses(sim):
    if (sim.testd / HYPOTHESIS_SET).is_dir():
        print(f"    {HYPOTHESIS_SET} already present", flush=True)
        return
    example = scm.scMPRA_data.from_parquet(sim.scmpradatp / "0.scmpra")
    cts = sorted(example.get_data(include_missing=False, columns=["cell_type"])["cell_type"]
                 .astype(str).unique())
    # One by-CRE set per cell type as the second member, then keep each
    # unordered pair once (comparison sorts after reference).
    frames = [scm.make_all_by_cre_hypotheses(counts=example, reference_cell_type=ct).to_dataframe()
              for ct in cts]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["comparison_cell_type"].astype(str) > df["reference_cell_type"].astype(str)]
    df = df.reset_index(drop=True)
    assert len(df), "no by-CRE hypotheses built"
    assert (df["comparison_CRE"] == df["reference_CRE"]).all(), "a row compares two CREs"
    key = df[["comparison_CRE", "comparison_cell_type", "reference_cell_type"]].astype(str)
    assert not key.duplicated().any(), "a pair appears twice"
    n_pairs = len(cts) * (len(cts) - 1) // 2
    per_cre = df.groupby("comparison_CRE").size()
    assert per_cre.max() <= n_pairs, f"{per_cre.max()} pairs for one CRE, max {n_pairs}"
    print(f"    {len(df)} hypotheses: {per_cre.size} CREs, {len(cts)} cell types, "
          f"{n_pairs} pairs each (median {int(per_cre.median())} present)", flush=True)
    sim.add_hypothesis_set(HYPOTHESIS_SET, scm.HypothesisSet.from_dataframe(df))
    sim.save()


def null_fpr(sim, test, gt_idx):
    rows = []
    for idx in range(N_SIMS_PER_DRAW):
        m = sim._merge_in_ground_truth(HYPOTHESIS_SET, test, index=idx).dropna(subset=["p_value"])
        prevalence = float((~m["gt_null"]).mean())
        # The ground truth fixes prevalence near 0.51; far off means the merge
        # or the hypothesis set is wrong, not that the biology changed.
        assert 0.35 < prevalence < 0.65, f"{test} gt{gt_idx} rep{idx}: prevalence {prevalence:.3f}"
        null = m[m["gt_null"]]
        rows.append({"gt_draw": gt_idx, "replicate": idx, "test": test,
                     "n_null": len(null), "n_tests": len(m), "prevalence": prevalence,
                     "fpr": float((null["p_value"] < ALPHA).mean())})
    return rows


def run(client, dataset):
    cfg = DATASETS[dataset]
    tests = ["mwu", "ttest", "ks"] + (["pseudobulk"] if cfg["has_replicates"] else [])
    # Without a reporter, the count tests store results as "<test>_deflated".
    stored = tests if cfg["has_reporter"] else [f"{t}_deflated" for t in tests]
    summaries, fprs = [], []
    for gt_idx in range(N_GT_DRAWS):
        name = f"{cfg['prefix']}_gt{gt_idx}"
        print(f"  {name}", flush=True)
        sim = scm.de_novo_simulation(location=SIM_ROOT, name=name, client=client)
        add_hypotheses(sim)
        for test in tests:
            if (sim.testd / HYPOTHESIS_SET / stored[tests.index(test)]).is_dir():
                print(f"    {test}: present, skipping", flush=True)
                continue
            getattr(sim, test)(HYPOTHESIS_SET, has_reporter=cfg["has_reporter"])
            sim.save()
            print(f"    {test}: done", flush=True)
        s = sim._all_classifier_summary(HYPOTHESIS_SET)
        s["gt_draw"] = gt_idx
        summaries.append(s)
        for test in stored:
            fprs += null_fpr(sim, test, gt_idx)

    summary = pd.concat(summaries, ignore_index=True)
    counts = summary["test"].value_counts().to_dict()
    assert set(counts) == set(stored), f"tests in summary: {sorted(counts)}"
    assert all(v == N_GT_DRAWS * N_SIMS_PER_DRAW for v in counts.values()), counts
    fpr = pd.DataFrame(fprs)

    outdir = Path(__file__).parent / dataset / "output"
    outdir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(outdir / f"{dataset}_5x5_ctspec_summary.tsv", sep="\t", index=False)
    fpr.to_csv(outdir / f"{dataset}_5x5_ctspec_fpr.tsv", sep="\t", index=False)
    print(summary.groupby("test")[["auroc", "auprc"]].agg(["median", "min", "max"]).round(3)
          .to_string(), flush=True)
    print(fpr.groupby("test")[["fpr", "prevalence"]].agg(["median", "min", "max"]).round(3)
          .to_string(), flush=True)


if __name__ == "__main__":
    dataset = sys.argv[1]
    assert dataset in DATASETS, f"dataset must be one of {sorted(DATASETS)}"
    slurm_mem = os.environ.get("SLURM_MEM_PER_NODE")
    mem = f"{int(int(slurm_mem) * 0.9)}MB" if slurm_mem else "8GB"
    cluster = LocalCluster(n_workers=1, threads_per_worker=2, processes=False, memory_limit=mem)
    client = Client(cluster)
    run(client, dataset)
    client.close()
    cluster.close()
    print("DONE", flush=True)
