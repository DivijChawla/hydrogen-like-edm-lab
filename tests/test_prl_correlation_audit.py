import pandas as pd

from hydrogen_edm.fit_global import fit_joint_cs_de, parameter_bound_from_fit
from scripts.prl_correlation_audit import _build_covariance_rows


def test_correlation_rows_do_not_include_diagonal_entries():
    exp = pd.DataFrame(
        {
            "obs_id": ["acme1_tho", "acme2_tho", "hff_jila"],
            "sigma_d": [5.2e-29, 6.7e-30, 2.5e-30],
        }
    )
    cov = _build_covariance_rows(exp, rho_tho_hff=0.25, rho_acme12=0.25, rho_acme1_hff=0.25)
    assert not ((cov["obs_id_i"] == cov["obs_id_j"]).any())


def test_direct_de_only_rho0_matches_weighted_combination_scale():
    exp = pd.read_csv("data/literature/direct_edm_measurements.csv")
    cov = _build_covariance_rows(exp, rho_tho_hff=0.0, rho_acme12=0.0, rho_acme1_hff=0.0)

    fit, _ = fit_joint_cs_de(
        exp,
        pd.DataFrame(),
        ci_level=0.95,
        blind_tag=None,
        covariance_df=cov,
        fit_mode="de-only",
    )
    bound = parameter_bound_from_fit(fit, parameter="d_e")

    sigma = exp["sigma_d"].to_numpy(float)
    sigma_comb = (1.0 / (1.0 / (sigma**2)).sum()) ** 0.5
    expected_bound_95 = 1.959963984540054 * sigma_comb

    # Should agree within ~1% for zero-centered direct rows with k_de_lit=1.
    rel = abs(bound - expected_bound_95) / expected_bound_95
    assert rel < 0.01
