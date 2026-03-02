import pandas as pd

from hydrogen_edm.uq import build_uncertainty_breakdown, summarize_from_coeff_scan


def test_uncertainty_breakdown_reports_dominant_component():
    out = build_uncertainty_breakdown({"basis": 0.08, "nuclear": 0.03, "fit": 0.05})
    assert out.total_frac > 0.08
    assert out.dominant_component == "basis"


def test_uq_summary_from_coeff_scan_has_positive_total():
    df = pd.DataFrame(
        {
            "system": ["Cs", "Cs", "Cs", "Tl", "Tl", "Tl"],
            "nuclear_model": ["fermi", "fermi", "gaussian", "fermi", "fermi", "gaussian"],
            "n_max": [4, 8, 8, 4, 8, 8],
            "k_cs_dhf": [1.0, 1.2, 1.1, 2.0, 2.3, 2.2],
            "k_cs_rpa": [1.1, 1.3, 1.2, 2.2, 2.5, 2.4],
            "k_cs_final": [1.15, 1.35, 1.24, 2.26, 2.55, 2.45],
            "mbpt_order3_frac_est": [0.03, 0.03, 0.03, 0.04, 0.04, 0.04],
        }
    )
    out = summarize_from_coeff_scan(df)
    assert out.total_frac > 0.0
    assert out.dominant_component in out.components
