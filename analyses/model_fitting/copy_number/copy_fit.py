"""
Copy-number likelihood for scMPRA without a transfection reporter, written for
Yin et al. (code name seelig).

Generative model. Cell i receives N_ib ~ Poisson(K_i p_b) copies of library
barcode b, where p_b is the barcode's share of the plasmid library (from DNA)
and K_i is the cell's expected number of deliveries. Each copy of a barcode of
CRE c in a cell of type t yields NB counts with mean mu[c, t] and size theta.
Copies of one barcode in one cell sum, and a (cell, barcode) pair is observed
iff the sum is positive. Two copy models:

    indep   copies transcribe independently: n copies -> NB(n mu, n theta)
    shared  copies share their noise:        n copies -> NB(n mu, theta)

and one reference model with no collisions, for comparison:

    single  a delivered barcode carries exactly one copy: delivered with
            probability 1 - exp(-lambda), then NB(mu, theta). This is the MOI
            prior made per-barcode, without the copy term.

Log-likelihood, lambda = K_i p_b:
    seen (y > 0):  log sum_{n>=1} Pois(n; lambda) NB(y | n copies)
    unseen:        log sum_{n>=0} Pois(n; lambda) P(0 | n copies)
Unseen pairs number cells x barcodes (~70M for Yin et al.). Their sum is taken
over all pairs, in closed form (indep) or over a cells x CREs matrix (shared,
single), and the seen pairs' zero terms are subtracted. That relies on every
barcode of one library unit having the same p_b, which holds because GEO
reports DNA per CRE.

Fitting is block coordinate ascent. Given theta and K the likelihood separates
over (CRE, cell type), so every mu takes one vectorised Newton step in log mu at
once; given mu and theta it separates over cells, so every K_i does the same;
theta and a joint rescaling (K up, mu down) are scalar Newton steps. Each step
is halved until the likelihood does not decrease. Standard errors of log mu come
from the per-(CRE, cell type) curvature, conditional on K and theta.
"""
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm

MODES = ("indep", "shared", "single")
LOG_MU_BOUNDS = (np.log(1e-6), np.log(1e4))
LOG_K_BOUNDS = (np.log(1e-2), np.log(1e6))
LOG_THETA_BOUNDS = (np.log(1e-2), np.log(1e3))
FD_STEP = 1e-3


# ---------------------------------------------------------------------------
# Elementwise densities
# ---------------------------------------------------------------------------

def log_nb(y, m, s):
    """log NB pmf, mean m, size s."""
    return (gammaln(y + s) - gammaln(s) - gammaln(y + 1.0)
            + s * (np.log(s) - np.log(s + m)) + y * (np.log(m) - np.log(s + m)))


def log_pois(n, lam):
    return n * np.log(lam) - lam - gammaln(n + 1.0)


def n_max(lam):
    """Copies to sum over so the Poisson tail beyond is negligible (> 8 sd)."""
    return np.ceil(lam + 8.0 * np.sqrt(lam) + 8.0).astype(np.int64)


def _mixture(lam, n_from, term):
    """log sum_{n = n_from}^{n_max(lam)} Pois(n; lam) * exp(term(n, idx)),
    elementwise, summing each element only as far as its own n_max."""
    nm = n_max(lam)
    order = np.argsort(-nm, kind="stable")
    neg_sorted = -nm[order]
    acc = np.full(lam.shape, -np.inf)
    for n in range(n_from, int(nm.max()) + 1):
        k = np.searchsorted(neg_sorted, -n, side="right")   # elements with n_max >= n
        idx = order[:k]
        acc[idx] = np.logaddexp(acc[idx], log_pois(n, lam[idx]) + term(n, idx))
    return acc


def log_seen(y, lam, mu, theta, mode):
    """log P(y) for observed pairs (y > 0)."""
    if mode == "single":
        return np.log(-np.expm1(-lam)) + log_nb(y, mu, theta)
    if mode == "indep":
        return _mixture(lam, 1, lambda n, i: log_nb(y[i], n * mu[i], n * theta))
    return _mixture(lam, 1, lambda n, i: log_nb(y[i], n * mu[i], theta))


def log_p0(lam, mu, theta, mode):
    """log P(no UMIs) for a (cell, barcode) pair."""
    log_q = theta * (np.log(theta) - np.log(theta + mu))      # one copy yields 0
    if mode == "indep":
        return -lam * (-np.expm1(log_q))
    if mode == "single":
        q = np.exp(log_q)
        return np.log(q + (1.0 - q) * np.exp(-lam))
    return _mixture(lam, 0, lambda n, i: theta * (np.log(theta) - np.log(theta + n * mu[i])))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class CopyData:
    """
    Observed pairs and library layout.

    obs_cell, obs_unit, obs_y   one entry per observed (cell, barcode), y > 0
    cell_type                   cell-type index per cell
    unit_p                      per-barcode library share for each unit (CRE)
    unit_nbc                    barcodes per unit
    unit_param                  activity parameter per unit (pooled controls
                                share one parameter, "reference")
    """

    def __init__(self, obs_cell, obs_unit, obs_y, cell_type, unit_p, unit_nbc,
                 unit_param, param_names, cell_type_names, unit_dna=None):
        self.obs_cell = np.asarray(obs_cell, dtype=np.int64)
        self.obs_unit = np.asarray(obs_unit, dtype=np.int64)
        self.obs_y = np.asarray(obs_y, dtype=float)
        self.cell_type = np.asarray(cell_type, dtype=np.int64)
        self.unit_p = np.asarray(unit_p, dtype=float)
        self.unit_nbc = np.asarray(unit_nbc, dtype=float)
        self.unit_param = np.asarray(unit_param, dtype=np.int64)
        self.param_names = list(param_names)
        self.cell_type_names = list(cell_type_names)
        self.unit_dna = None if unit_dna is None else np.asarray(unit_dna, dtype=float)

        self.n_cells = self.cell_type.size
        self.n_param = len(self.param_names)
        self.n_ct = len(self.cell_type_names)
        self.obs_param = self.unit_param[self.obs_unit]
        self.obs_ct = self.cell_type[self.obs_cell]
        self.obs_p = self.unit_p[self.obs_unit]
        self.obs_pt = self.obs_param * self.n_ct + self.obs_ct
        self.cells_of_ct = [np.flatnonzero(self.cell_type == t) for t in range(self.n_ct)]

        assert (self.obs_y > 0).all(), "observed counts must be positive"
        assert abs((self.unit_p * self.unit_nbc).sum() - 1.0) < 1e-9, \
            f"library shares sum to {(self.unit_p * self.unit_nbc).sum()}, not 1"
        assert (self.unit_p > 0).all(), "a library unit has zero abundance"
        assert self.obs_cell.max() < self.n_cells and self.obs_unit.max() < self.unit_p.size
        assert np.bincount(self.obs_cell, minlength=self.n_cells).min() > 0, \
            "every cell must have at least one observed barcode"
        assert self.unit_param.max() == self.n_param - 1

    def distinct_per_cell(self):
        return np.bincount(self.obs_cell, minlength=self.n_cells)


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------

def loglik(data, log_mu, log_k, theta, mode):
    """
    Returns (by_param, by_cell): the log-likelihood split by (param, cell type)
    with K and theta held, and by cell with mu and theta held. Each sums to the
    total log-likelihood.
    """
    mu = np.exp(log_mu)                                  # (n_param, n_ct)
    k = np.exp(log_k)
    lam_o = k[data.obs_cell] * data.obs_p
    mu_o = mu[data.obs_param, data.obs_ct]
    obs_term = log_seen(data.obs_y, lam_o, mu_o, theta, mode) - log_p0(lam_o, mu_o, theta, mode)

    by_param = np.bincount(data.obs_pt, weights=obs_term, minlength=data.n_param * data.n_ct)
    by_cell = np.bincount(data.obs_cell, weights=obs_term, minlength=data.n_cells)

    # all (cell, barcode) pairs as if unseen; seen pairs were corrected above
    w_unit = data.unit_nbc * data.unit_p                  # library share of each unit
    for t, cells in enumerate(data.cells_of_ct):
        mu_u = mu[data.unit_param, t]
        if mode == "indep":
            one_minus_q = -np.expm1(theta * (np.log(theta) - np.log(theta + mu_u)))
            by_cell[cells] += -k[cells] * (w_unit * one_minus_q).sum()
            unit_sum = -(w_unit * one_minus_q) * k[cells].sum()
        else:
            lam = k[cells][:, None] * data.unit_p[None, :]
            m = np.broadcast_to(mu_u[None, :], lam.shape)
            lp0 = log_p0(lam.ravel(), m.ravel(), theta, mode).reshape(lam.shape) * data.unit_nbc[None, :]
            by_cell[cells] += lp0.sum(axis=1)
            unit_sum = lp0.sum(axis=0)
        by_param[np.arange(data.n_param) * data.n_ct + t] += np.bincount(
            data.unit_param, weights=unit_sum, minlength=data.n_param)
    return by_param.reshape(data.n_param, data.n_ct), by_cell


def _newton(f, x, bounds, max_halvings=10):
    """One vectorised Newton step on separable f (elementwise objective), with
    per-element step halving. Returns new x, objective there, and curvature at
    the old x."""
    h = FD_STEP
    f0, fp, fm = f(x), f(x + h), f(x - h)
    g = (fp - fm) / (2 * h)
    curv = (fp - 2 * f0 + fm) / h ** 2
    step = np.where(curv < 0, -g / np.where(curv < 0, curv, -1.0), np.sign(g) * 0.5)
    step = np.clip(step, -2.0, 2.0)
    xn = np.clip(x + step, *bounds)
    fn = f(xn)
    for _ in range(max_halvings):
        bad = fn < f0
        if not bad.any():
            break
        step = np.where(bad, step / 2, step)
        xn = np.where(bad, np.clip(x + step, *bounds), xn)
        fn = f(xn)
    bad = fn < f0
    xn = np.where(bad, x, xn)
    fn = np.where(bad, f0, fn)
    return xn, fn, curv


class CopyFit:
    def __init__(self, data, mode, theta=1.6, log_mu=None, log_k=None, fit_theta=True):
        assert mode in MODES, f"mode must be one of {MODES}"
        self.data, self.mode, self.fit_theta = data, mode, fit_theta
        self.theta = float(theta)
        self.log_mu = self._init_mu() if log_mu is None else np.array(log_mu, dtype=float)
        self.log_k = self._init_k() if log_k is None else np.array(log_k, dtype=float)
        self.history = []

    def _init_mu(self):
        d = self.data
        s = np.bincount(d.obs_pt, weights=d.obs_y, minlength=d.n_param * d.n_ct)
        n = np.bincount(d.obs_pt, minlength=d.n_param * d.n_ct)
        m = np.where(n > 0, s / np.maximum(n, 1), 0.1)
        return np.log(np.clip(m, 1e-3, None)).reshape(d.n_param, d.n_ct)

    def _init_k(self):
        """Skew-aware occupancy estimate from distinct barcodes, which ignores
        silent deliveries and so starts K low."""
        d = self.data
        dist = d.distinct_per_cell().astype(float)
        p = np.repeat(d.unit_p, d.unit_nbc.astype(int))
        log1m = np.log1p(-p)
        lo, hi = dist.copy(), np.maximum(4 * dist, 10.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            e = p.size - np.exp(np.outer(mid, log1m)).sum(axis=1) if mid.size < 2000 else None
            if e is None:   # chunk for memory
                e = np.concatenate([p.size - np.exp(np.outer(mid[j:j + 1000], log1m)).sum(axis=1)
                                    for j in range(0, mid.size, 1000)])
            lo, hi = np.where(e < dist, mid, lo), np.where(e < dist, hi, mid)
        return np.log(np.maximum(0.5 * (lo + hi), 1.0))

    def total(self, log_mu=None, log_k=None, theta=None):
        bp, _ = loglik(self.data, self.log_mu if log_mu is None else log_mu,
                       self.log_k if log_k is None else log_k,
                       self.theta if theta is None else theta, self.mode)
        return bp.sum()

    def step(self):
        d = self.data
        self.log_mu, _, self.curv_mu = _newton(
            lambda x: loglik(d, x, self.log_k, self.theta, self.mode)[0], self.log_mu, LOG_MU_BOUNDS)
        self.log_k, _, _ = _newton(
            lambda x: loglik(d, self.log_mu, x, self.theta, self.mode)[1], self.log_k, LOG_K_BOUNDS)
        # joint rescaling along the K-mu ridge: K * e^s, mu * e^-s
        s, _, _ = _newton(lambda s: np.atleast_1d(self.total(self.log_mu - s[0], self.log_k + s[0])),
                          np.zeros(1), (-5.0, 5.0))
        self.log_mu = np.clip(self.log_mu - s[0], *LOG_MU_BOUNDS)
        self.log_k = np.clip(self.log_k + s[0], *LOG_K_BOUNDS)
        if self.fit_theta:
            lt, _, _ = _newton(lambda x: np.atleast_1d(self.total(theta=np.exp(x[0]))),
                               np.atleast_1d(np.log(self.theta)), LOG_THETA_BOUNDS)
            self.theta = float(np.exp(lt[0]))
        ll = self.total()
        self.history.append({"loglik": ll, "theta": self.theta, "ridge_shift": float(s[0]),
                             "median_k": float(np.exp(np.median(self.log_k)))})
        return ll

    def fit(self, max_cycles=1000, tol=1e-5, verbose=True):
        prev = self.total()
        for cycle in range(max_cycles):
            ll = self.step()
            if verbose and (cycle % 10 == 0):
                h = self.history[-1]
                print(f"  cycle {cycle}: loglik {ll:.3f} theta {h['theta']:.4f} "
                      f"median K {h['median_k']:.2f} ridge {h['ridge_shift']:+.2e}", flush=True)
            assert ll >= prev - 1e-6 * abs(prev), f"log-likelihood decreased: {prev} -> {ll}"
            if ll - prev < tol:
                break
            prev = ll
        self.converged = (ll - prev) < tol
        self.n_cycles = cycle + 1
        # final curvature for standard errors
        _, _, self.curv_mu = _newton(
            lambda x: loglik(self.data, x, self.log_k, self.theta, self.mode)[0], self.log_mu, LOG_MU_BOUNDS)
        self.loglik = self.total()
        if verbose:
            print(f"  done: {self.n_cycles} cycles, converged={self.converged}, loglik {self.loglik:.3f}, "
                  f"theta {self.theta:.4f}", flush=True)
        return self

    def activities(self, reference="reference"):
        """Per (param, cell type): log mu, SE, and the contrast against reference."""
        d = self.data
        se = np.where(self.curv_mu < 0, np.sqrt(-1.0 / np.where(self.curv_mu < 0, self.curv_mu, -1.0)), np.nan)
        n_obs = np.bincount(d.obs_pt, minlength=d.n_param * d.n_ct).reshape(d.n_param, d.n_ct)
        r = d.param_names.index(reference)
        rows = []
        for t, ct in enumerate(d.cell_type_names):
            diff = self.log_mu[:, t] - self.log_mu[r, t]
            se_diff = np.sqrt(se[:, t] ** 2 + se[r, t] ** 2)
            z = diff / se_diff
            rows.append(pd.DataFrame({
                "cre_id": d.param_names, "cell_type": ct,
                "log_mu": self.log_mu[:, t], "se_log_mu": se[:, t], "n_obs": n_obs[:, t],
                "log2_fc": diff / np.log(2), "z": z, "p_value": 2 * norm.sf(np.abs(z)),
                "at_lower_bound": self.log_mu[:, t] <= LOG_MU_BOUNDS[0] + 1e-9,
            }))
        out = pd.concat(rows, ignore_index=True)
        return out[out["cre_id"] != reference].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Yin et al. loader
# ---------------------------------------------------------------------------

def load_yin(tsv, dna_csv, neg_controls, max_distinct=None, barcodes_per_cre=5):
    """CopyData for Yin et al. from the UMI-wise TSV and the GEO DNA table.
    Cells with more than max_distinct observed barcodes are dropped whole."""
    df = pd.read_csv(tsv, sep="\t")
    g = pd.read_csv(dna_csv).rename(columns={"enhancer_sequence": "cre_id", "R1-MPRA_DNA": "dna"})
    assert g["cre_id"].is_unique and (g["dna"] > 0).all()
    assert not df.duplicated(["rep_id", "cell_bc", "mpra_bc"]).any(), "TSV not one row per (cell, barcode)"
    assert (df["umis_mpra_bc"] > 0).all(), "TSV holds non-positive counts"
    assert set(neg_controls) <= set(g["cre_id"]), "a negative control is missing from the DNA table"

    bc_per_cre = df.groupby("cre_id")["mpra_bc"].nunique()
    assert bc_per_cre.max() <= barcodes_per_cre, f"a CRE has {bc_per_cre.max()} barcodes observed"
    assert set(df["cre_id"]) <= set(g["cre_id"]), "observed CRE absent from the DNA table"

    df["cell"] = df["rep_id"].astype(str) + ":" + df["cell_bc"].astype(str)
    assert df.groupby("cell")["cell_type"].nunique().max() == 1, "cell with two cell types"
    n_rows, n_cells = len(df), df["cell"].nunique()
    if max_distinct is not None:
        dist = df.groupby("cell").size()
        keep = dist.index[dist <= max_distinct]
        df = df[df["cell"].isin(keep)]
        print(f"  max_distinct={max_distinct}: kept {df['cell'].nunique()}/{n_cells} cells, "
              f"{len(df)}/{n_rows} observations", flush=True)

    units = g["cre_id"].to_numpy()
    unit_idx = pd.Series(np.arange(units.size), index=units)
    param_of_unit = np.where(np.isin(units, neg_controls), "reference", units)
    param_names = ["reference"] + [u for u in units if u not in set(neg_controls)]
    param_idx = pd.Series(np.arange(len(param_names)), index=param_names)

    cell_codes, cell_names = pd.factorize(df["cell"])
    ct_of_cell = df.groupby(cell_codes)["cell_type"].first().sort_index()
    ct_names = sorted(ct_of_cell.unique())
    ct_idx = ct_of_cell.map({c: i for i, c in enumerate(ct_names)}).to_numpy()

    dna = g["dna"].to_numpy(dtype=float)
    unit_p = dna / dna.sum() / barcodes_per_cre
    return CopyData(
        obs_cell=cell_codes, obs_unit=unit_idx.loc[df["cre_id"]].to_numpy(),
        obs_y=df["umis_mpra_bc"].to_numpy(), cell_type=ct_idx,
        unit_p=unit_p, unit_nbc=np.full(units.size, barcodes_per_cre),
        unit_param=param_idx.loc[param_of_unit].to_numpy(),
        param_names=param_names, cell_type_names=ct_names, unit_dna=dna,
    )
