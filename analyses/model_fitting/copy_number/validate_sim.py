"""
Validate copy_fit on simulated data with known truth, on Yin et al.'s library
layout (GEO DNA abundances, 5 barcodes per CRE, pooled negative controls) and
cell counts.

The generator is independent of the likelihood code: it draws deliveries per
cell, a barcode per delivery from the DNA shares, and counts per delivery
(indep: one NB draw per delivery, summed per (cell, barcode); shared: one
NB(n mu, theta) draw per (cell, barcode) carrying n copies), then keeps the
positive pairs. Cells with no positive pair are unobservable and dropped.

Reports, per fitted mode: theta, recovery of log mu (bias, error SD), the
slope of the log2 FC error against log2 DNA (abundance bias; 0 if the model is
right), 95% CI coverage of log2 FC against truth, and fitted vs true K.

Usage:
    python validate_sim.py --gen indep --fit indep single [--moi 150] [--cells-frac 1.0]
Writes output/validate_<gen>_moi<moi>_seed<seed>.tsv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import copy_fit as cf

REPO = HERE.parents[2]
DNA_CSV = REPO / "analyses/preprocessing/seelig/data/GSE269036_R1-MPRA_processed_data.csv.gz"
sys.path.insert(0, str(REPO / "analyses/simulation/dnalib"))
from calibrate_delivery import NEG_CONTROLS   # noqa: E402

CELLS = {"HepG2": 5858, "K562": 4478}
BPC = 5


def layout():
    g = pd.read_csv(DNA_CSV).rename(columns={"enhancer_sequence": "cre_id", "R1-MPRA_DNA": "dna"})
    units = g["cre_id"].to_numpy()
    is_ctrl = np.isin(units, NEG_CONTROLS)
    assert is_ctrl.sum() == 2
    param_names = ["reference"] + list(units[~is_ctrl])
    unit_param = np.where(is_ctrl, 0, 0)
    unit_param[~is_ctrl] = np.arange(1, (~is_ctrl).sum() + 1)
    dna = g["dna"].to_numpy(float)
    return units, unit_param, param_names, dna, dna / dna.sum() / BPC


def generate(mu, theta, moi, alpha, gen_mode, cells, rng, unit_p, unit_param):
    """Positive (cell, barcode) counts, plus the true deliveries per kept cell."""
    ct_names = sorted(cells)
    cell_type = np.repeat(np.arange(len(ct_names)), [cells[c] for c in ct_names])
    r = 1.0 / alpha
    k = rng.negative_binomial(r, r / (r + moi), size=cell_type.size)
    p_bc = np.repeat(unit_p, BPC)
    p_bc = p_bc / p_bc.sum()
    cell = np.repeat(np.arange(cell_type.size), k)
    bc = rng.choice(p_bc.size, size=cell.size, p=p_bc)
    m = mu[unit_param[bc // BPC], cell_type[cell]]
    key = cell.astype(np.int64) * p_bc.size + bc
    uk, inv, n_copies = np.unique(key, return_inverse=True, return_counts=True)
    if gen_mode == "indep":
        y_delivery = rng.negative_binomial(theta, theta / (theta + m))
        y = np.bincount(inv, weights=y_delivery).astype(np.int64)
    else:
        m_pair = mu[unit_param[(uk % p_bc.size) // BPC], cell_type[uk // p_bc.size]]
        y = rng.negative_binomial(theta, theta / (theta + n_copies * m_pair))
    seen = y > 0
    obs_cell_raw = uk[seen] // p_bc.size
    obs_bc = uk[seen] % p_bc.size
    kept, obs_cell = np.unique(obs_cell_raw, return_inverse=True)
    true_rate = 1.0 - uk.size / cell.size
    return dict(obs_cell=obs_cell, obs_unit=obs_bc // BPC, obs_y=y[seen],
                cell_type=cell_type[kept], k_true=k[kept], ct_names=ct_names,
                true_collision_rate=true_rate, n_cells_dropped=cell_type.size - kept.size,
                frac_copies_gt1_among_seen=float((n_copies[seen] > 1).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", choices=["indep", "shared"], default="indep")
    ap.add_argument("--fit", nargs="+", default=["indep", "single"])
    ap.add_argument("--moi", type=float, default=150.0)
    ap.add_argument("--alpha", type=float, default=1.5)
    ap.add_argument("--theta", type=float, default=1.6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cells-frac", type=float, default=1.0)
    ap.add_argument("--max-cycles", type=int, default=400)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    units, unit_param, param_names, dna, unit_p = layout()
    n_param = len(param_names)
    cells = {c: max(1, int(n * a.cells_frac)) for c, n in CELLS.items()}
    mu = np.exp(rng.normal(np.log(0.3), 1.0, size=(n_param, len(cells))))
    mu[0, :] = 0.2                                     # reference baseline
    sim = generate(mu, a.theta, a.moi, a.alpha, a.gen, cells, rng, unit_p, unit_param)
    print(f"generated: {sim['obs_y'].size} observed pairs, {sim['cell_type'].size} cells kept "
          f"({sim['n_cells_dropped']} dropped with nothing seen), true collision rate "
          f"{sim['true_collision_rate']:.4f}, seen pairs with >1 copy {sim['frac_copies_gt1_among_seen']:.4f}",
          flush=True)

    data = cf.CopyData(sim["obs_cell"], sim["obs_unit"], sim["obs_y"], sim["cell_type"],
                       unit_p, np.full(units.size, BPC), unit_param, param_names, sim["ct_names"],
                       unit_dna=dna)
    param_dna = np.bincount(unit_param, weights=dna, minlength=n_param)
    true_fc = (np.log(mu) - np.log(mu[0]))[1:] / np.log(2)          # (n_param-1, n_ct)

    rows = []
    for mode in a.fit:
        print(f"--- fit {mode} on {a.gen}-generated data ---", flush=True)
        t0 = time.time()
        f = cf.CopyFit(data, mode).fit(max_cycles=a.max_cycles)
        act = f.activities()
        est = act.pivot(index="cre_id", columns="cell_type", values="log2_fc").loc[param_names[1:], sim["ct_names"]].to_numpy()
        se = act.pivot(index="cre_id", columns="cell_type", values="se_log_mu")
        se_ref = np.sqrt(-1.0 / f.curv_mu[0])
        se_fc = np.sqrt(se.loc[param_names[1:], sim["ct_names"]].to_numpy() ** 2 + se_ref[None, :] ** 2) / np.log(2)
        nobs = act.pivot(index="cre_id", columns="cell_type", values="n_obs").loc[param_names[1:], sim["ct_names"]].to_numpy()
        err = est - true_fc
        ok = (nobs >= 10) & np.isfinite(err) & np.isfinite(se_fc)
        x = np.log2(param_dna[1:])[:, None].repeat(len(sim["ct_names"]), axis=1)
        slope = np.polyfit(x[ok], err[ok], 1)[0]
        cover = float((np.abs(err[ok]) <= 1.96 * se_fc[ok]).mean())
        k_ratio = np.exp(f.log_k) / np.maximum(sim["k_true"], 1)
        row = {"gen": a.gen, "fit": mode, "moi": a.moi, "alpha": a.alpha, "seed": a.seed,
               "theta_true": a.theta, "theta_fit": f.theta, "loglik": f.loglik,
               "converged": f.converged, "n_cycles": f.n_cycles, "seconds": time.time() - t0,
               "n_pairs_scored": int(ok.sum()),
               "log2fc_bias_median": float(np.median(err[ok])),
               "log2fc_err_sd": float(np.std(err[ok])),
               "slope_err_per_log2dna": float(slope),
               "ci95_coverage": cover,
               "k_fit_over_true_median": float(np.median(k_ratio)),
               "k_log_corr": float(np.corrcoef(f.log_k, np.log(np.maximum(sim["k_true"], 1)))[0, 1]),
               "mu_ref_fit_over_true": float(np.exp(f.log_mu[0, 0]) / mu[0, 0]),
               "true_collision_rate": sim["true_collision_rate"]}
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        rows.append(row)

    out = HERE / "output"
    out.mkdir(exist_ok=True)
    path = out / f"validate_{a.gen}_moi{a.moi:g}_seed{a.seed}.tsv"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
