"""The fitter against closed forms, finite differences, simulated truth, and two independent implementations."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import approx_fprime
from scipy.stats import chi2, nbinom

from scMPRAforge.fit import _negative_loglik, fit

# numpy on macOS raises these for products of ordinary finite arrays; the fits are checked to be finite and converged
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")


def one_hot(codes, k):
    return sp.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)), shape=(len(codes), k))


def draw(rng, mu, theta, pi=0.0):
    return np.where(rng.random(len(mu)) < pi, 0, rng.negative_binomial(theta, theta / (theta + mu)))


def categorical(seed, n, k, zinb):
    rng = np.random.default_rng(seed)
    codes, rep = rng.integers(0, k, n), rng.integers(0, 3, n)
    beta, gamma = rng.normal(0.5, 0.8, k), np.array([-1.0, -0.3, 0.4])
    pi = 1 / (1 + np.exp(-gamma[rep])) if zinb else 0.0
    return one_hot(codes, k), one_hot(rep, 3), draw(rng, np.exp(beta[codes]), 0.5, pi), beta, gamma


@pytest.mark.parametrize("zinb", [False, True])
def test_likelihood_and_gradient(zinb):
    X, Z, y, beta, gamma = categorical(0, 200, 4, zinb)
    par = np.r_[beta, gamma if zinb else [], np.log(0.7)] + 0.1
    w = np.random.default_rng(1).integers(1, 5, len(y)).astype(float)
    mu, theta = np.exp(X @ par[:4]), np.exp(par[-1])
    prob = nbinom.pmf(y, theta, theta / (theta + mu))
    if zinb:
        pi = 1 / (1 + np.exp(-(Z @ par[4:-1])))
        prob = pi * (y == 0) + (1 - pi) * prob
    value, gradient = _negative_loglik(par, X, Z, y.astype(float), w, zinb)
    assert value == pytest.approx(-(w @ np.log(prob)), rel=1e-10)
    numeric = approx_fprime(par, lambda p: _negative_loglik(p, X, Z, y.astype(float), w, zinb)[0], 1e-6)
    assert gradient == pytest.approx(numeric, rel=1e-3, abs=1e-2)


def assert_truth_not_rejected(f, X, Z, y, beta, gamma, theta, zinb):
    """
    Twice the log-likelihood gained by fitting, over the true parameters, is chi-squared with one degree of freedom
    per parameter. A fit that stops early falls below zero, and a biased one gains too much.
    """
    truth = np.r_[beta, gamma if zinb else [], np.log(theta)]
    gain = 2 * (f.loglik + _negative_loglik(truth, sp.csr_matrix(X), sp.csr_matrix(Z), y.astype(float), np.ones(len(y)), zinb)[0])
    assert f.converged
    assert 0 < gain < chi2.ppf(1 - 1e-4, len(truth)), f"gain {gain:.1f} for {len(truth)} parameters"


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("zinb", [False, True])
def test_recovers_categorical_truth(zinb, seed):
    X, Z, y, beta, gamma = categorical(seed, 100_000, 20, zinb)
    f = fit(X, y, Z=Z if zinb else None, zinb=zinb)
    assert_truth_not_rejected(f, X, Z, y, beta, gamma, 0.5, zinb)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("zinb", [False, True])
def test_recovers_continuous_truth(zinb, seed):
    rng = np.random.default_rng(seed)
    x, beta, gamma = rng.normal(size=50_000), np.array([0.3, 0.8, -0.5]), np.array([-0.8])
    X, Z = np.c_[np.ones(len(x)), x, x ** 2], np.ones((len(x), 1))
    y = draw(rng, np.exp(X @ beta), 0.5, 1 / (1 + np.exp(-gamma[0])) if zinb else 0.0)
    assert_truth_not_rejected(fit(X, y, zinb=zinb), X, Z, y, beta, gamma, 0.5, zinb)


def test_nb_fits_group_means_exactly():
    X, _, y, *_ = categorical(4, 5_000, 10, False)
    means = (X.T @ y) / np.asarray(X.sum(0)).ravel()
    assert np.exp(fit(X, y).beta) == pytest.approx(means, rel=1e-3)


@pytest.mark.parametrize("zinb", [False, True])
def test_weights_stand_for_repeated_rows(zinb):
    X, Z, y, *_ = categorical(5, 2_000, 5, zinb)
    w = np.random.default_rng(0).integers(1, 6, len(y))
    again = np.repeat(np.arange(len(y)), w)
    a = fit(X, y, Z=Z if zinb else None, w=w, zinb=zinb)
    b = fit(X[again], y[again], Z=Z[again] if zinb else None, zinb=zinb)
    assert a.loglik == pytest.approx(b.loglik, rel=1e-9)
    assert a.beta == pytest.approx(b.beta, abs=1e-3)
    assert a.n_rows == b.n_rows < len(y)


def test_zinb_is_never_worse_than_nb():
    for seed in range(5):
        X, Z, y, *_ = categorical(seed, 3_000, 8, False)
        assert fit(X, y, Z=Z, zinb=True).loglik >= fit(X, y).loglik - 1e-3


def test_poisson_data_reaches_the_theta_bound():
    rng = np.random.default_rng(6)
    f = fit(np.ones((20_000, 1)), rng.binomial(10, 0.2, 20_000))  # less variable than a Poisson
    assert f.converged and f.theta > 1e4
    assert np.exp(f.beta[0]) == pytest.approx(2.0, abs=0.05)


def test_group_without_counts_goes_to_zero_and_leaves_the_rest_alone():
    X, _, y, *_ = categorical(7, 5_000, 5, False)
    empty = np.asarray(X[:, 0].todense()).ravel() == 1
    y = np.where(empty, 0, y)
    f, rest = fit(X, y), fit(X[~empty][:, 1:], y[~empty])
    assert f.converged and np.exp(f.beta[0]) < 1e-3
    assert f.beta[1:] == pytest.approx(rest.beta, abs=1e-2)
    assert f.theta == pytest.approx(rest.theta, rel=1e-2)


@pytest.mark.parametrize("bad, message", [
    (dict(y=[0, 0, 0]), "every count is zero"), (dict(y=[1, -1, 2]), "counts"), (dict(y=[1, 0.5, 2]), "counts"),
    (dict(y=[1, 2]), "rows differ"), (dict(w=[1, -1, 1]), "non-negative"), (dict(Z=np.ones((3, 1))), "zinb=True"),
    (dict(X=[[1], [np.nan], [1]]), "finite")])
def test_bad_input_is_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        fit(**({"X": np.ones((3, 1)), "y": [1, 0, 2]} | bad))


def test_agrees_with_statsmodels():
    discrete = pytest.importorskip("statsmodels.discrete.discrete_model")
    X, _, y, *_ = categorical(8, 5_000, 4, False)
    other = discrete.NegativeBinomial(y, X.toarray(), loglike_method="nb2").fit(disp=0, maxiter=500)
    f = fit(X, y)
    assert f.loglik == pytest.approx(other.llf, abs=1e-2)
    assert np.r_[f.beta, 1 / f.theta] == pytest.approx(other.params, abs=1e-2)


def test_at_least_as_good_as_tensorzinb():
    tensorzinb = pytest.importorskip("tensorzinb.tensorzinb")
    X, Z, y, *_ = categorical(9, 3_000, 4, True)
    other = tensorzinb.TensorZINB(endog=y, exog=X.toarray(), exog_infl=Z.toarray()).fit(init_method="nb", device_type="CPU")
    ours = fit(X, y, Z=Z, zinb=True).loglik
    assert ours >= float(np.sum(other["llf_total"])) - 0.01
    assert ours == pytest.approx(float(np.sum(other["llf_total"])), rel=1e-3)
