#!/usr/bin/env python3
"""Construct an uncertainty/sensitivity budget beyond basis cutoff."""

from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.observables import pt_induced_edm_diagonalized, pt_induced_edm_perturbative
from hydrogen_edm.pt_profiles import convert_sigma_between_profiles
from hydrogen_edm.radial import get_radial_integration_options, set_radial_integration_options


def _compute_single(z: int, n_max: int, g_pt: float, sigma: float, profile: str) -> tuple[float, float]:
    basis = build_nlm_basis(n_max=n_max, z_nuc=z, m_filter=[0])
    d_pert = pt_induced_edm_perturbative(basis, g_pt=g_pt, sigma=sigma, pt_profile=profile)
    d_diag = pt_induced_edm_diagonalized(basis, g_pt=g_pt, sigma=sigma, pt_profile=profile, e_field=0.0)
    return float(d_pert), float(d_diag)


def _md_table(rows: list[dict[str, str]]) -> str:
    lines = [
        "| Source | Estimate (abs, a.u.) | Method |",
        "|---|---:|---|",
    ]
    for r in rows:
        lines.append(f"| {r['source']} | {r['estimate']} | {r['method']} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=".")
    p.add_argument("--output-dir", default="outputs/uncertainty_budget")
    p.add_argument("--z", type=int, default=1)
    p.add_argument("--n-max-list", default="10,12,14")
    p.add_argument("--g-pt", type=float, default=5e-4)
    p.add_argument("--sigma", type=float, default=0.35)
    args = p.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = (root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    n_list = [int(x.strip()) for x in args.n_max_list.split(",") if x.strip()]
    if len(n_list) < 2:
        raise ValueError("n-max-list must include at least two values")

    # Basis-cutoff and method-gap contributions
    basis_rows = []
    for n in n_list:
        d_pert, d_diag = _compute_single(args.z, n, args.g_pt, args.sigma, "gaussian")
        basis_rows.append({"n_max": n, "d_pert": d_pert, "d_diag": d_diag, "abs_gap": abs(d_diag - d_pert)})
    bdf = pd.DataFrame(basis_rows).sort_values("n_max")
    bdf.to_csv(out_dir / "basis_convergence.csv", index=False)

    d_last = float(bdf.iloc[-1]["d_diag"])
    basis_delta = float(abs(bdf.iloc[-1]["d_diag"] - bdf.iloc[-2]["d_diag"]))
    method_gap = float(bdf.iloc[-1]["abs_gap"])

    # Quadrature/integration sensitivity
    opts_default = get_radial_integration_options()
    d_default = d_last
    quad_rows = []
    settings = [
        ("loose", {"epsabs": 1e-9, "epsrel": 1e-7, "limit": 200, "upper_bohr_mult": 50.0}),
        ("tight", {"epsabs": 1e-12, "epsrel": 1e-10, "limit": 500, "upper_bohr_mult": 80.0}),
    ]
    for name, opts in settings:
        set_radial_integration_options(**opts, clear_cache=True)
        _, d = _compute_single(args.z, n_list[-1], args.g_pt, args.sigma, "gaussian")
        quad_rows.append({"setting": name, "d_diag": d, "abs_shift_from_default": abs(d - d_default)})
    set_radial_integration_options(**opts_default, clear_cache=True)
    qdf = pd.DataFrame(quad_rows)
    qdf.to_csv(out_dir / "quadrature_sensitivity.csv", index=False)
    quad_unc = float(qdf["abs_shift_from_default"].max()) if not qdf.empty else 0.0

    # Profile sensitivity: raw vs RMS-matched
    _, d_gauss = _compute_single(args.z, n_list[-1], args.g_pt, args.sigma, "gaussian")
    _, d_y_raw = _compute_single(args.z, n_list[-1], args.g_pt, args.sigma, "yukawa")
    sigma_y_match = convert_sigma_between_profiles(args.sigma, "gaussian", "yukawa")
    _, d_y_match = _compute_single(args.z, n_list[-1], args.g_pt, sigma_y_match, "yukawa")
    profile_df = pd.DataFrame(
        [
            {"case": "gaussian", "sigma": args.sigma, "d_diag": d_gauss},
            {"case": "yukawa_raw_sigma", "sigma": args.sigma, "d_diag": d_y_raw},
            {"case": "yukawa_rms_matched", "sigma": sigma_y_match, "d_diag": d_y_match},
        ]
    )
    profile_df.to_csv(out_dir / "profile_sensitivity.csv", index=False)
    profile_unc = float(abs(d_y_match - d_gauss))
    profile_param_artifact = float(abs(d_y_raw - d_y_match))

    # Threshold sensitivity from novelty outputs if available
    thr_file = root / "outputs" / "novelty_hunt_gaussian" / "threshold_robustness.csv"
    if thr_file.exists():
        tdf = pd.read_csv(thr_file)
        expz_spread = float(tdf["exp_Z"].max() - tdf["exp_Z"].min())
        exps_spread = float(tdf["exp_sigma"].max() - tdf["exp_sigma"].min())
    else:
        expz_spread = float("nan")
        exps_spread = float("nan")

    unc_rows = [
        {
            "source": "basis_truncation",
            "estimate": f"{basis_delta:.3e}",
            "method": f"|d(n={n_list[-1]})-d(n={n_list[-2]})|",
        },
        {
            "source": "perturbative_vs_diagonalized",
            "estimate": f"{method_gap:.3e}",
            "method": f"|d_diag-d_pert| at n={n_list[-1]}",
        },
        {
            "source": "quadrature_settings",
            "estimate": f"{quad_unc:.3e}",
            "method": "max shift under loose/tight integration options",
        },
        {
            "source": "profile_family_after_rms_match",
            "estimate": f"{profile_unc:.3e}",
            "method": "|d_yukawa(rms-matched)-d_gaussian|",
        },
        {
            "source": "profile_parametrization_artifact",
            "estimate": f"{profile_param_artifact:.3e}",
            "method": "|d_yukawa(raw sigma)-d_yukawa(rms-matched)|",
        },
    ]

    finite_terms = [basis_delta, method_gap, quad_unc, profile_unc]
    total_rss = float(sqrt(sum(x * x for x in finite_terms)))

    summary = {
        "reference_point": {
            "Z": args.z,
            "n_max": n_list[-1],
            "g_pt": args.g_pt,
            "sigma_gaussian": args.sigma,
            "sigma_yukawa_rms_match": sigma_y_match,
            "d_reference": d_last,
        },
        "uncertainty_terms_abs": {
            "basis_truncation": basis_delta,
            "method_gap": method_gap,
            "quadrature": quad_unc,
            "profile_family_rms_matched": profile_unc,
            "profile_parametrization_artifact": profile_param_artifact,
        },
        "rss_total_abs_excluding_parametrization_artifact": total_rss,
        "threshold_sensitivity": {
            "exp_Z_spread": expz_spread,
            "exp_sigma_spread": exps_spread,
        },
        "files": {
            "basis_convergence": str(out_dir / "basis_convergence.csv"),
            "quadrature_sensitivity": str(out_dir / "quadrature_sensitivity.csv"),
            "profile_sensitivity": str(out_dir / "profile_sensitivity.csv"),
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "uncertainty_budget.md").write_text(
        "\n".join(
            [
                "# Uncertainty Budget",
                "",
                "Reference observable: diagonalized many-term toy EDM proxy at the stated reference point.",
                "",
                _md_table(unc_rows),
                "",
                f"RSS total (excluding explicit parametrization artifact term): `{total_rss:.3e}` a.u.",
                "",
                "Threshold sensitivity (from novelty_hunt_gaussian if present):",
                f"- spread(exp_Z): `{expz_spread:.3e}`",
                f"- spread(exp_sigma): `{exps_spread:.3e}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"summary": str(out_dir / "summary.json"), "md": str(out_dir / "uncertainty_budget.md")}, indent=2))


if __name__ == "__main__":
    main()
