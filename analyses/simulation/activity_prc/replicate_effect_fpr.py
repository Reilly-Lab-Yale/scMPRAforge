#!/usr/bin/env python3
"""False-positive rate of each activity test on true nulls, with and without a
between-replicate activity effect.

The 5x5 activity benchmark sets 70% of (CRE, cell type) activities equal to
the reference. A test's false-positive rate is the fraction of those true
nulls with raw p < ALPHA. With Bounds.replicate_sd > 0 the simulator gives
every non-reference CRE a per-replicate deviation of mean 1, so a true null is
null on average over replicates but not within any one replicate -- the case
in which a test that treats cells as independent over-rejects.

One run per simulation family, named as the 5x5 drivers name them:
shendure, cohen, seelig (canonical, replicate SD 0) and <dataset>-repsd<sd>.
Every test present in the hypothesis set is scored.

    python replicate_effect_fpr.py <name> [<name> ...]
        -> replicate_effect/output/<name>_activity_fpr.tsv
"""
import os
import sys
from pathlib import Path

import pandas as pd
import scMPRAforge as scm
from dask.distributed import Client, LocalCluster

SIM_ROOT = Path("/nfs/roberts/project/pi_skr2/shared/tabula_data_new/simulated")
HYPOTHESIS_SET = "hs_all_ct"
N_GT_DRAWS = 5
ALPHA = 0.05
OUT = Path(__file__).resolve().parent / "replicate_effect" / "output"


def fpr_rows(client, name):
    rows = []
    for gt_idx in range(N_GT_DRAWS):
        sim = scm.de_novo_simulation(location=SIM_ROOT, name=f"{name}_5x5_activity_gt{gt_idx}",
                                     client=client)
        tests = sorted(d.name for d in (sim.testd / HYPOTHESIS_SET).iterdir() if d.is_dir())
        assert tests, f"{name} gt{gt_idx}: no tests run"
        for test in tests:
            for idx in range(sim.get_state_field("n_sims")):
                m = sim._merge_in_ground_truth(HYPOTHESIS_SET, test, index=idx).dropna(subset=["p_value"])
                null_frac = float(m["gt_null"].mean())
                # the benchmark sets 70% of activities to the reference
                assert 0.5 < null_frac < 0.9, f"{name} gt{gt_idx} {test} rep{idx}: null fraction {null_frac:.3f}"
                null = m[m["gt_null"]]
                rows.append({"name": name, "gt_draw": gt_idx, "replicate": idx, "test": test,
                             "n_null": len(null), "n_tests": len(m),
                             "fpr": float((null["p_value"] < ALPHA).mean()),
                             "tpr": float((m.loc[~m["gt_null"], "p_value"] < ALPHA).mean())})
        print(f"{name} gt{gt_idx}: {', '.join(tests)}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = sys.argv[1:]
    assert names, "give at least one simulation family name"
    mem = os.environ.get("SLURM_MEM_PER_NODE")
    client = Client(LocalCluster(n_workers=1, threads_per_worker=2, processes=False,
                                 memory_limit=f"{int(int(mem) * 0.9)}MB" if mem else "auto"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        t = fpr_rows(client, name)
        t.to_csv(OUT / f"{name}_activity_fpr.tsv", sep="\t", index=False)
        print(t.groupby("test")[["fpr", "tpr"]].agg(["median", "min", "max"]).round(3).to_string(), flush=True)
