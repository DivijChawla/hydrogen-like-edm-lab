import numpy as np

from hydrogen_edm.inference import interval_68, weighted_linear_coupling_estimate


def test_weighted_linear_estimate_noise_free_exact_recovery():
    k = np.array([1.0, -2.0, 0.5, 3.0], dtype=float)
    g_true = -2.5e-4
    y = k * g_true
    s = np.full_like(k, 1e-6)
    est = weighted_linear_coupling_estimate(k, y, s)
    assert abs(est.g_hat - g_true) < 1e-14
    lo, hi = interval_68(est)
    assert lo < g_true < hi


def test_weighted_linear_estimate_rejects_bad_errors():
    k = np.array([1.0, 2.0], dtype=float)
    y = np.array([1.0, 2.0], dtype=float)
    s = np.array([1.0, 0.0], dtype=float)
    try:
        weighted_linear_coupling_estimate(k, y, s)
    except ValueError:
        return
    raise AssertionError("expected ValueError for non-positive errors")
