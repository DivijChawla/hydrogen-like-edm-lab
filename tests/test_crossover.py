import numpy as np
import pandas as pd

from hydrogen_edm.crossover import detect_transition, fit_expz, sliding_expz


def test_fit_expz_recovers_known_power_law():
    rows = []
    for z in [10, 12, 14, 16]:
        for sigma in [0.1, 0.2]:
            for nmax in [4, 5]:
                c = (z**0.6) * (sigma**2.0) * (nmax**0.1)
                rows.append({"Z": z, "sigma": sigma, "n_max": nmax, "c_breakdown": c})
    df = pd.DataFrame(rows)
    fit = fit_expz(df, bootstrap=200, seed=3)
    assert abs(fit["exp_Z"] - 0.6) < 0.08
    assert fit["exp_Z_lo"] < fit["exp_Z"] < fit["exp_Z_hi"]


def test_detect_transition_identifies_ordered_sign_change():
    sliding = pd.DataFrame(
        {
            "z_min": [10, 12, 14, 20, 22],
            "z_max": [16, 18, 20, 26, 28],
            "exp_Z_lo": [-0.8, -0.5, -0.2, 0.1, 0.2],
            "exp_Z_hi": [-0.2, -0.1, 0.1, 0.6, 0.8],
        }
    )
    out = detect_transition(sliding)
    assert out.has_negative_window
    assert out.has_positive_window
    assert out.ordered_transition
    assert np.isclose(out.z_neg_max, 18.0)
    assert np.isclose(out.z_pos_min, 20.0)


def test_sliding_expz_returns_expected_number_of_windows():
    rows = []
    for z in [6, 8, 10, 12, 14]:
        for sigma in [0.1, 0.2]:
            for nmax in [4, 5]:
                rows.append({"Z": z, "sigma": sigma, "n_max": nmax, "c_breakdown": z * sigma * nmax})
    df = pd.DataFrame(rows)
    out = sliding_expz(df, window_size=3, bootstrap=50, seed=1)
    assert len(out) == 3
