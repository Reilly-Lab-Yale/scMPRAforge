"""
Wald test for the cell-type-specificity benchmark (see ct_specificity.py).

Wald reads fitted models rather than counts, and a cell-type contrast needs the
by-CRE models, which the 5x5 sims were never fit with. This fits them (NB,
same settings as the by-cell-type activity fits), precomputes the Wald
covariances, and runs Wald on the hs_ct_spec hypothesis set. Yin et al. is
excluded, as for the activity Wald: its fits omit the MOI correction.

Run it on a COPY of the sims, never the shared originals: fit_orthos writes
orthos/<idx> and the precompute writes auto/<idx>, which hold the by-cell-type
models the activity Wald was computed from. Those results stay in
tests/hs_all_ct/wald_auto either way, but the inputs to them are replaced.

Each phase must run in its own process. TensorZINB.fit() calls
tf.compat.v1.disable_eager_execution(), which lasts for the process, and the
sandwich covariance in the precompute needs eager mode; run in one process,
every Wald SE after a fit is NaN. "all" therefore runs each phase as a
subprocess.

Appends the Wald rows to <ds>_5x5_ctspec_{summary,fpr}.tsv.

Usage:
    CTSPEC_SIM_ROOT=/path/to/copy python ct_specificity_wald.py <dataset> [phase]
    dataset: shendure or cohen; phase: fit, precomp, wald, metrics or all
"""
import os
import sys
from pathlib import Path

import pandas as pd
import scMPRAforge as scm
from dask.distributed import Client, LocalCluster

from ct_specificity import (DATASETS, HYPOTHESIS_SET, N_GT_DRAWS, N_SIMS_PER_DRAW,
                             add_hypotheses, null_fpr)

SIM_ROOT = Path(os.environ["CTSPEC_SIM_ROOT"])
SHARED = Path("/nfs/roberts/project/pi_skr2/shared")
assert SHARED not in SIM_ROOT.resolve().parents, \
    f"{SIM_ROOT} is the shared original; run on a copy (see docstring)"
WALD = "wald_auto"


# CTSPEC_GT="2" (or "0,3") limits fit/precomp/wald to those ground-truth
# draws, so the CPU-bound fit can run one draw per job. Metrics scores all.
GT_DRAWS = [int(g) for g in os.environ["CTSPEC_GT"].split(",")] \
    if os.environ.get("CTSPEC_GT") else list(range(N_GT_DRAWS))
assert set(GT_DRAWS) <= set(range(N_GT_DRAWS)), f"CTSPEC_GT out of range: {GT_DRAWS}"


def sims(client, dataset, draws=None):
    for gt_idx in (GT_DRAWS if draws is None else draws):
        name = f"{DATASETS[dataset]['prefix']}_gt{gt_idx}"
        yield gt_idx, scm.de_novo_simulation(location=SIM_ROOT, name=name, client=client)


def phase_fit(client, dataset):
    for gt_idx, sim in sims(client, dataset):
        print(f"  gt{gt_idx}: fitting by-CRE NB models", flush=True)
        sim.fit_orthos(direction="by_cre", serial_orthos=True, nb_only=True,
                       phantom_compress=False)
        client.gather(sim.futures["ortho"].to_list())
        sim.save()


def phase_precomp(client, dataset):
    # As in the 5x5 drivers: load each ortho directly instead of
    # sim.precompute_wald(), which nests Dask tasks and deadlocks one worker.
    for gt_idx, sim in sims(client, dataset):
        autod = sim.fullp / "auto"
        autod.mkdir(exist_ok=True)
        done = []
        for idx in range(N_SIMS_PER_DRAW):
            orth = scm.ortho.load(client, path=sim.orthod, name=str(idx))
            assert orth.by_cre is not None, f"gt{gt_idx} rep{idx}: no by-CRE models"
            orth.precompute_wald(client, cov_method="sandwich")
            orth.save(path=autod, name=str(idx))
            done.append(client.submit(lambda: True))
            print(f"  gt{gt_idx} rep{idx}: precomputed", flush=True)
        sim.futures["auto"] = done
        sim.save()


def phase_wald(client, dataset):
    for gt_idx, sim in sims(client, dataset):
        add_hypotheses(sim)   # this copy may predate the current hypothesis set
        if (sim.testd / HYPOTHESIS_SET / WALD).is_dir():
            print(f"  gt{gt_idx}: {WALD} present, skipping", flush=True)
            continue
        if "auto" not in sim.futures.columns:
            sim.futures["auto"] = [client.submit(lambda: True) for _ in range(N_SIMS_PER_DRAW)]
        sim.wald(HYPOTHESIS_SET, cov_method="auto")
        sim.save()
        print(f"  gt{gt_idx}: wald done", flush=True)


def phase_metrics(client, dataset):
    assert GT_DRAWS == list(range(N_GT_DRAWS)), "metrics scores every draw; unset CTSPEC_GT"
    summaries, fprs = [], []
    for gt_idx, sim in sims(client, dataset, list(range(N_GT_DRAWS))):
        s = sim._classifier_summary(HYPOTHESIS_SET, test_type=WALD)
        s["test"], s["gt_draw"] = WALD, gt_idx
        summaries.append(s)
        fprs += null_fpr(sim, WALD, gt_idx)
    wald_sum, wald_fpr = pd.concat(summaries, ignore_index=True), pd.DataFrame(fprs)
    assert len(wald_sum) == N_GT_DRAWS * N_SIMS_PER_DRAW, f"{len(wald_sum)} Wald summaries"

    outdir = Path(__file__).parent / dataset / "output"
    for kind, new in (("summary", wald_sum), ("fpr", wald_fpr)):
        f = outdir / f"{dataset}_5x5_ctspec_{kind}.tsv"
        old = pd.read_csv(f, sep="\t")
        n_old = len(old)
        old = old[old["test"] != WALD]          # rerunnable: replace, never duplicate
        merged = pd.concat([old, new[old.columns]], ignore_index=True)
        assert len(merged) == len(old) + len(new), f"{kind}: {n_old} -> {len(merged)}"
        merged.to_csv(f, sep="\t", index=False)
        print(f"  wrote {f.name}: {len(merged)} rows", flush=True)
    print(wald_sum[["auroc", "auprc"]].describe().loc[["50%", "min", "max"]].round(3).to_string())
    print(wald_fpr[["fpr", "prevalence"]].describe().loc[["50%", "min", "max"]].round(3).to_string())


PHASES = {"fit": phase_fit, "precomp": phase_precomp, "wald": phase_wald, "metrics": phase_metrics}

if __name__ == "__main__":
    dataset = sys.argv[1]
    phase = sys.argv[2] if len(sys.argv) > 2 else "all"
    assert dataset in ("shendure", "cohen"), "Wald runs on shendure and cohen only"
    assert phase in PHASES or phase == "all", f"phase must be one of {list(PHASES)} or all"
    if phase == "all":
        import subprocess
        for name in PHASES:
            subprocess.run([sys.executable, __file__, dataset, name], check=True)
        sys.exit(0)
    # One worker with two threads, as in the 5x5 drivers: the serial ortho fit
    # holds one thread and submits its per-model fits to the other.
    cluster = LocalCluster(n_workers=1, threads_per_worker=2, processes=False,
                           memory_limit=os.environ.get("CTSPEC_MEM", "20GB"))
    client = Client(cluster)
    print(client.dashboard_link, flush=True)
    print(f"== {dataset}: {phase}", flush=True)
    PHASES[phase](client, dataset)
    client.close()
    cluster.close()
    print("DONE", flush=True)
