import numpy as np
import pandas as pd

from hydrogen_edm.collapse import (
    pair_breakdown_maps,
    pair_breakdown_maps_rms_matched,
    summarize_abs_log10_mismatch,
)


def test_pair_breakdown_maps_and_summary():
    reference = pd.DataFrame(
        {
            "Z": [1, 2],
            "sigma": [0.1, 0.1],
            "n_max": [10, 10],
            "threshold": [1e-5, 1e-5],
            "g_breakdown": [1.0, 2.0],
        }
    )
    comparison = pd.DataFrame(
        {
            "Z": [1, 2],
            "sigma": [0.1, 0.1],
            "n_max": [10, 10],
            "threshold": [1e-5, 1e-5],
            "g_breakdown": [0.1, 4.0],
        }
    )
    paired = pair_breakdown_maps(reference, comparison)
    assert len(paired) == 2
    stats = summarize_abs_log10_mismatch(paired["abs_log10_ratio"].to_numpy())
    expected = np.median(np.abs(np.log10(np.array([0.1 / 1.0, 4.0 / 2.0]))))
    assert np.isclose(stats["median_abs_log10_ratio"], expected, rtol=0.0, atol=1e-12)


def test_pair_breakdown_maps_rms_matched_pairs_rows():
    gaussian = pd.DataFrame(
        {
            "Z": [1],
            "sigma": [0.08],
            "n_max": [10],
            "threshold": [1e-5],
            "g_breakdown": [1.0],
        }
    )
    yukawa_rms = pd.DataFrame(
        {
            "Z": [1],
            "sigma": [0.028284],
            "n_max": [10],
            "threshold": [1e-5],
            "g_breakdown": [1.0],
        }
    )
    paired = pair_breakdown_maps_rms_matched(gaussian, yukawa_rms, round_decimals=6)
    assert len(paired) == 1
    assert abs(float(paired["abs_log10_ratio"].iloc[0])) < 1e-12
