import numpy as np
import pandas as pd
import pytest
import json

from hydrogen_edm.fit_global import (
    c_s_bound,
    compare_to_literature_bounds,
    conservative_bound_with_uq,
    evaluate_novelty_gate,
    fit_joint_cs_de,
    legacy_single_parameter_bound,
    summarize_sota_audit,
)


def test_joint_fit_recovers_synthetic_parameters():
    c_true = -2.2e-8
    d_true = 1.1e-9
    coeff = pd.DataFrame(
        {
            "system": ["Cs", "Tl", "Fr"],
            "k_cs_final": [2.0, -3.0, 4.5],
            "k_de_final": [1.0, 1.5, -2.0],
        }
    )
    y = coeff["k_cs_final"].to_numpy(float) * c_true + coeff["k_de_final"].to_numpy(float) * d_true
    exp = pd.DataFrame(
        {
            "system": ["Cs", "Tl", "Fr"],
            "observable": ["edm_proxy", "edm_proxy", "edm_proxy"],
            "value": y,
            "stat_err": [1e-10, 1e-10, 1e-10],
            "syst_err": [1e-11, 1e-11, 1e-11],
            "corr_group": ["edm_global", "edm_global", "edm_global"],
            "source": ["synthetic", "synthetic", "synthetic"],
        }
    )
    fit, _ = fit_joint_cs_de(exp, coeff, ci_level=0.95, blind_tag=None)
    assert abs(fit.c_s_hat - c_true) < 1e-11
    assert abs(fit.d_e_hat - d_true) < 1e-11
    assert c_s_bound(fit) > abs(c_true)


def test_novelty_gate_fails_if_improvement_missing():
    fit_summary = {"fit": {"c_s_bound": 2.0e-8, "ci_level": 0.95, "chi2_ndof": 1.2}}
    uq_summary = {"total_frac": 0.2, "components": {"basis": 0.1, "nuclear": 0.1}}
    benchmark_summary = {"all_pass": True}
    prereg = {
        "prior_best_bound": 1.0e-8,
        "min_improvement_factor": 1.5,
        "max_total_uq_frac": 0.35,
        "max_chi2_ndof": 3.0,
    }
    out = evaluate_novelty_gate(
        fit_summary=fit_summary,
        uq_summary=uq_summary,
        benchmark_summary=benchmark_summary,
        prereg_card=prereg,
    )
    assert out["novelty_gate_pass"] is False
    assert out["gate_components"]["improvement_pass"] is False


def test_joint_fit_with_row_coefficients_and_covariance_table():
    c_true = 1.8e-3
    d_true = -2.5e-3
    exp = pd.DataFrame(
        {
            "obs_id": ["o1", "o2", "o3", "o4"],
            "system": ["Xe", "Tl", "Hg", "ThO"],
            "observable": ["edm_proxy"] * 4,
            "k_cs_lit": [2.0, -1.0, 0.5, 3.0],
            "k_de_lit": [1.0, 2.0, -2.0, 0.3],
            "value": [0.0, 0.0, 0.0, 0.0],
            "stat_err": [0.0, 0.0, 0.0, 0.0],
            "syst_err": [0.0, 0.0, 0.0, 0.0],
            "corr_group": ["lit_cov"] * 4,
            "source": ["lit"] * 4,
        }
    )
    A = exp[["k_cs_lit", "k_de_lit"]].to_numpy(float)
    theta = np.array([c_true, d_true], dtype=float)
    exp["value"] = A @ theta

    sigma = np.array([1.0e-3, 2.0e-3, 1.5e-3, 2.5e-3], dtype=float)
    cov_rows = []
    for obs_id, s in zip(exp["obs_id"], sigma, strict=True):
        cov_rows.append({"obs_id_i": obs_id, "obs_id_j": obs_id, "covariance": float(s * s)})
    cov_df = pd.DataFrame(cov_rows)

    fit, used = fit_joint_cs_de(exp, pd.DataFrame(), covariance_df=cov_df, ci_level=0.95, blind_tag=None)
    assert abs(fit.c_s_hat - c_true) < 1e-10
    assert abs(fit.d_e_hat - d_true) < 1e-10
    assert set(used["coeff_source"]) == {"literature_row"}


def test_compare_to_literature_bounds():
    fit_summary = {
        "fit": {
            "c_s_hat": 0.0,
            "d_e_hat": 0.0,
            "c_s_sigma": 1.0e-9,
            "d_e_sigma": 1.0e-29,
            "ci_level": 0.95,
        }
    }
    priors = pd.DataFrame(
        {
            "parameter": ["C_S", "C_S", "d_e"],
            "bound": [9.1e-9, 1.2e-8, 4.2e-29],
            "ci_level": [0.95, 0.95, 0.95],
            "source": ["paper_a", "paper_b", "paper_a"],
        }
    )
    out = compare_to_literature_bounds(fit_summary=fit_summary, prior_bounds=priors, parameter="C_S")
    assert out["parameter"] == "c_s"
    assert out["prior_best"] == 9.1e-9
    assert out["improvement_factor"] > 1.0


def test_compare_to_literature_bounds_normalizes_ci():
    fit_summary = {
        "fit": {
            "c_s_hat": 0.0,
            "d_e_hat": 0.0,
            "c_s_sigma": 1.0e-9,
            "d_e_sigma": 1.0e-29,
            "ci_level": 0.95,
            "fit_mode": "de-only",
        }
    }
    priors = pd.DataFrame(
        {
            "parameter": ["d_e"],
            "bound": [4.1e-30],
            "ci_level": [0.90],
            "fit_mode": ["de-only"],
            "source": ["ref"],
        }
    )
    out = compare_to_literature_bounds(
        fit_summary=fit_summary,
        prior_bounds=priors,
        parameter="d_e",
        fit_mode="de-only",
        normalize_to_fit_ci=True,
    )
    assert out["prior_best"] > 4.1e-30


def test_fit_mode_cs_only_freezes_de_to_zero():
    coeff = pd.DataFrame({"system": ["A", "B", "C"], "k_cs_final": [1.0, 2.0, -1.0], "k_de_final": [9.0, -2.0, 5.0]})
    c_true = 3.2e-4
    exp = pd.DataFrame(
        {
            "system": ["A", "B", "C"],
            "observable": ["edm_proxy", "edm_proxy", "edm_proxy"],
            "value": coeff["k_cs_final"].to_numpy(float) * c_true,
            "stat_err": [1e-3, 1e-3, 1e-3],
            "syst_err": [0.0, 0.0, 0.0],
            "corr_group": ["g1", "g2", "g3"],
            "source": ["synthetic", "synthetic", "synthetic"],
        }
    )
    fit, _ = fit_joint_cs_de(exp, coeff, fit_mode="cs-only")
    assert abs(fit.c_s_hat - c_true) < 1e-7
    assert fit.d_e_hat == 0.0
    assert fit.fit_mode == "cs-only"


def test_compare_to_literature_bounds_respects_fit_mode():
    fit_summary = {"fit": {"c_s_hat": 0.0, "d_e_hat": 0.0, "c_s_sigma": 1e-9, "d_e_sigma": 1e-29, "ci_level": 0.95, "fit_mode": "joint"}}
    priors = pd.DataFrame(
        {
            "parameter": ["C_S"],
            "bound": [9.1e-9],
            "ci_level": [0.95],
            "fit_mode": ["cs-only"],
            "source": ["paper_a"],
        }
    )
    with pytest.raises(ValueError):
        compare_to_literature_bounds(fit_summary=fit_summary, prior_bounds=priors, parameter="C_S", fit_mode="joint")


def test_conservative_bound_with_uq_behaviour():
    nominal = 4.0e-9
    out = conservative_bound_with_uq(nominal, uq_total_frac=0.30, safety_factor=1.0)
    assert out > nominal
    assert abs(out - (nominal / 0.70)) < 1e-15


def test_legacy_single_parameter_bound_formula():
    b = legacy_single_parameter_bound(sigma_obs=4.1e-30 / 1.6448536269514722, coeff=1.0, ci_level=0.90)
    assert abs(b - 4.1e-30) < 1e-42


def test_sota_audit_auto_policy_uses_fit_only_for_lit_rows(tmp_path):
    fit = {
        "fit": {
            "c_s_hat": 0.0,
            "d_e_hat": 0.0,
            "c_s_sigma": 2.0e-9,
            "d_e_sigma": 1.0e-29,
            "cov_csd": 0.0,
            "chi2": 0.0,
            "ndof": 1,
            "ci_level": 0.95,
            "fit_mode": "joint",
        },
        "rows_used": 10,
        "rows_with_literature_coeff": 10,
        "rows_with_model_coeff": 0,
    }
    uq = {
        "total_frac": 0.40,
        "components": {"fit_model": 0.02, "correlation_truncation": 0.39},
    }
    pri = pd.DataFrame(
        {
            "parameter": ["C_S"],
            "bound": [9.1e-9],
            "ci_level": [0.95],
            "fit_mode": ["joint"],
            "source": ["ref"],
        }
    )
    fit_p = tmp_path / "fit.json"
    uq_p = tmp_path / "uq.json"
    pri_p = tmp_path / "pri.csv"
    fit_p.write_text(json.dumps(fit), encoding="utf-8")
    uq_p.write_text(json.dumps(uq), encoding="utf-8")
    pri.to_csv(pri_p, index=False)

    out = summarize_sota_audit(
        fit_summary_path=str(fit_p),
        uq_summary_path=str(uq_p),
        prior_bounds_path=str(pri_p),
        parameter="C_S",
        fit_mode="joint",
        safety_factor=1.0,
        uq_policy="auto",
    )
    assert abs(out["uq_total_frac_effective"] - 0.02) < 1e-12
