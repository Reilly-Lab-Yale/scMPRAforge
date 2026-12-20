"""Occupancy collision estimator: uniform closed form vs abundance-aware."""
import numpy as np
import pytest

from scMPRAforge.utils import deliveries_from_distinct, collision_rate


def simulate(p, n_cells, mean_k, rng):
    """Deliveries per cell ~ Poisson(mean_k); barcodes drawn with abundances p.
    Returns distinct barcodes per cell, true deliveries per cell."""
    k = rng.poisson(mean_k, size=n_cells)
    d = np.array([np.unique(rng.choice(p.size, size=ki, p=p)).size for ki in k])
    return d, k


def test_uniform_abundances_reproduce_closed_form():
    d = np.array([0, 1, 5, 40, 199])
    b = 200
    closed = deliveries_from_distinct(d, b)
    weighted = deliveries_from_distinct(d, b, abundances=np.full(b, 1.0 / b))
    np.testing.assert_allclose(weighted, closed, rtol=1e-9, atol=1e-9)


def test_closed_form_matches_inline_formula():
    d = np.array([3.0, 17.0, 80.0])
    b = 120
    legacy = np.log(1 - d / b) / np.log((b - 1) / b)
    np.testing.assert_allclose(deliveries_from_distinct(d, b), legacy, rtol=1e-12)


def test_weighted_recovers_true_collisions_on_skewed_library():
    rng = np.random.default_rng(7)
    p = rng.lognormal(0.0, 1.2, size=400)
    p /= p.sum()
    d, k = simulate(p, n_cells=3000, mean_k=60, rng=rng)
    true_rate = 1.0 - d.sum() / k.sum()
    uniform = collision_rate(d, p.size)
    weighted = collision_rate(d, p.size, abundances=p)
    assert uniform < 0.7 * true_rate, (uniform, true_rate)       # uniform undercounts
    assert weighted == pytest.approx(true_rate, rel=0.08), (weighted, true_rate)


def test_all_barcodes_seen_is_rejected():
    with pytest.raises(AssertionError):
        deliveries_from_distinct(np.array([10]), 10)
