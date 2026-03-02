"""Command line interface for Hydrogen-like EDM Lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .basis_dirac import build_dirac_basis
from .basis_nonrel import basis_summary, build_nlm_basis
from .dhf import run_dhf_benchmark
from .dirac_sps import dirac_sps_edm_diagonalized, dirac_sps_edm_perturbative
from .fit_global import (
    conservative_bound_with_uq,
    evaluate_novelty_gate,
    load_json,
    summarize_global_fit,
    summarize_literature_comparison,
    summarize_sota_audit,
)
from .hamiltonian import build_hamiltonian
from .mbpt import apply_mbpt_dataframe
from .many_electron import build_configuration, many_electron_edm_diagonalized, many_electron_edm_perturbative
from .observables import (
    induced_dipole,
    n2_stark_numeric_shifts,
    polarizability_1s_discrete,
    polarizability_1s_exact,
    pt_induced_edm_diagonalized,
    pt_induced_edm_perturbative,
    stark_n2_expected_shifts,
)
from .operators import build_z_matrix
from .rpa import apply_rpa_dataframe
from .solver import diagonalize
from .uq import summarize_from_coeff_scan


def _parse_nmax_list(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _parse_csv_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _write_optional_json(payload: dict, path: str | None) -> None:
    if path is None:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


def cmd_basis(args: argparse.Namespace) -> None:
    basis = build_nlm_basis(n_max=args.n_max, z_nuc=args.z, m_filter=args.m_filter)
    payload = basis_summary(basis)
    payload["sample_states"] = [str(s) for s in basis.states[: min(12, len(basis.states))]]
    _write_optional_json(payload, args.output)


def cmd_stark(args: argparse.Namespace) -> None:
    basis = build_nlm_basis(n_max=args.n_max, z_nuc=args.z)
    z_op = build_z_matrix(basis)
    alpha_discrete = polarizability_1s_discrete(basis, z_op)
    alpha_exact = polarizability_1s_exact(args.z)

    numeric = n2_stark_numeric_shifts(e_field=args.e_field, z_nuc=args.z)
    expected = stark_n2_expected_shifts(e_field=args.e_field, z_nuc=args.z)

    payload = {
        "Z": args.z,
        "n_max": args.n_max,
        "e_field": args.e_field,
        "alpha_1s_discrete_bound_sum": alpha_discrete,
        "alpha_1s_exact_bound_plus_continuum": alpha_exact,
        "alpha_1s_missing_continuum_piece": alpha_exact - alpha_discrete,
        "n2_numeric_shifts": numeric.tolist(),
        "n2_expected_shifts": expected.tolist(),
        "max_abs_shift_error": float(np.max(np.abs(numeric - expected))),
    }
    _write_optional_json(payload, args.output)


def cmd_pt_edm(args: argparse.Namespace) -> None:
    basis = build_nlm_basis(n_max=args.n_max, z_nuc=args.z, m_filter=[0])
    d_pert = pt_induced_edm_perturbative(basis, g_pt=args.g_pt, sigma=args.sigma, pt_profile=args.pt_profile)
    d_diag = pt_induced_edm_diagonalized(
        basis,
        g_pt=args.g_pt,
        sigma=args.sigma,
        pt_profile=args.pt_profile,
        e_field=args.e_field,
    )
    payload = {
        "Z": args.z,
        "n_max": args.n_max,
        "g_pt": args.g_pt,
        "sigma": args.sigma,
        "pt_profile": args.pt_profile,
        "e_field": args.e_field,
        "edm_perturbative": d_pert,
        "edm_diagonalized": d_diag,
        "abs_difference": float(abs(d_diag - d_pert)),
    }
    _write_optional_json(payload, args.output)


def cmd_levels(args: argparse.Namespace) -> None:
    basis = build_nlm_basis(
        n_max=args.n_max,
        z_nuc=args.z,
        m_filter=args.m_filter,
    )
    h = build_hamiltonian(
        basis,
        e_field=args.e_field,
        g_pt=args.g_pt,
        sigma=args.sigma,
        pt_profile=args.pt_profile,
    )
    evals, evecs = diagonalize(h)
    z_op = build_z_matrix(basis)

    k = min(args.num_levels, len(evals))
    payload = {
        "Z": args.z,
        "n_max": args.n_max,
        "e_field": args.e_field,
        "g_pt": args.g_pt,
        "sigma": args.sigma,
        "pt_profile": args.pt_profile,
        "num_levels": k,
        "levels": [],
    }
    for i in range(k):
        payload["levels"].append(
            {
                "index": i,
                "energy": float(evals[i]),
                "dipole_z": induced_dipole(evecs[:, i], z_op),
            }
        )
    _write_optional_json(payload, args.output)


def cmd_scan(args: argparse.Namespace) -> None:
    rows = []
    for n_max in _parse_nmax_list(args.n_max_list):
        basis = build_nlm_basis(n_max=n_max, z_nuc=args.z, m_filter=[0])
        rows.append(
            {
                "n_max": n_max,
                "Z": args.z,
                "g_pt": args.g_pt,
                "sigma": args.sigma,
                "pt_profile": args.pt_profile,
                "edm_perturbative": pt_induced_edm_perturbative(
                    basis, g_pt=args.g_pt, sigma=args.sigma, pt_profile=args.pt_profile
                ),
                "edm_diagonalized": pt_induced_edm_diagonalized(
                    basis, g_pt=args.g_pt, sigma=args.sigma, pt_profile=args.pt_profile
                ),
            }
        )

    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_json(out, orient="records", indent=2)
    print(f"Wrote {out}")


def cmd_make_figures(args: argparse.Namespace) -> None:
    from .plotting import make_all_figures

    out = make_all_figures(args.output_dir)
    _write_optional_json({"figures": out}, args.output)


def cmd_dirac_sps(args: argparse.Namespace) -> None:
    m_filter = args.m_j_filter if args.m_j_filter else [-0.5, 0.5]
    basis = build_dirac_basis(n_max=args.n_max, z_nuc=args.z, m_j_filter=m_filter)
    d_pert = dirac_sps_edm_perturbative(
        basis,
        c_s=args.c_s,
        sigma=args.sigma,
        nuclear_profile=args.nuclear_profile,
        small_component_scale=args.small_component_scale,
    )
    d_diag = dirac_sps_edm_diagonalized(
        basis,
        c_s=args.c_s,
        sigma=args.sigma,
        nuclear_profile=args.nuclear_profile,
        e_field=args.e_field,
        small_component_scale=args.small_component_scale,
    )
    payload = {
        "Z": args.z,
        "n_max": args.n_max,
        "dimension": len(basis),
        "m_j_filter": m_filter,
        "c_s": args.c_s,
        "sigma": args.sigma,
        "nuclear_profile": args.nuclear_profile,
        "small_component_scale": args.small_component_scale,
        "e_field": args.e_field,
        "edm_perturbative": d_pert,
        "edm_diagonalized": d_diag,
        "abs_difference": float(abs(d_diag - d_pert)),
        "note": "one-electron Dirac-Coulomb radial-spinor model (not many-body)",
    }
    _write_optional_json(payload, args.output)


def cmd_many_electron(args: argparse.Namespace) -> None:
    config = build_configuration(args.config)
    basis = build_nlm_basis(n_max=args.n_max, z_nuc=args.z)
    d_pert, c_pert = many_electron_edm_perturbative(
        basis,
        config=config,
        g_pt=args.g_pt,
        sigma=args.sigma,
        pt_profile=args.pt_profile,
    )
    d_diag, c_diag = many_electron_edm_diagonalized(
        basis,
        config=config,
        g_pt=args.g_pt,
        sigma=args.sigma,
        pt_profile=args.pt_profile,
        e_field=args.e_field,
    )
    payload = {
        "Z": args.z,
        "n_max": args.n_max,
        "config": args.config,
        "g_pt": args.g_pt,
        "sigma": args.sigma,
        "pt_profile": args.pt_profile,
        "e_field": args.e_field,
        "edm_perturbative_total": d_pert,
        "edm_diagonalized_total": d_diag,
        "abs_difference_total": float(abs(d_diag - d_pert)),
        "contributions_perturbative": c_pert,
        "contributions_diagonalized": c_diag,
        "note": "independent-particle many-electron proxy (not full many-body)",
    }
    _write_optional_json(payload, args.output)


def cmd_dhf_benchmark(args: argparse.Namespace) -> None:
    coeff_df, summary = run_dhf_benchmark(
        systems=_parse_csv_list(args.systems),
        n_max_list=_parse_nmax_list(args.n_max_list),
        nuclear_models=_parse_csv_list(args.nuclear_model_list),
        data_dir=args.data_dir,
        rel_threshold=args.calibration_threshold,
        sigma=args.sigma,
    )
    if args.coeff_output:
        p = Path(args.coeff_output)
        p.parent.mkdir(parents=True, exist_ok=True)
        coeff_df.to_csv(p, index=False)
        summary["coeff_table"] = str(p)
    _write_optional_json(summary, args.output)


def cmd_cpv_coeff_scan(args: argparse.Namespace) -> None:
    coeff_dhf, summary = run_dhf_benchmark(
        systems=_parse_csv_list(args.systems),
        n_max_list=_parse_nmax_list(args.n_max_list),
        nuclear_models=_parse_csv_list(args.nuclear_model_list),
        data_dir=args.data_dir,
        rel_threshold=args.calibration_threshold,
        sigma=args.sigma,
    )
    coeff_rpa = apply_rpa_dataframe(coeff_dhf)
    coeff_mbpt = apply_mbpt_dataframe(coeff_rpa)

    dhf_rows = coeff_dhf.copy()
    dhf_rows["correlation_level"] = "dhf"
    dhf_rows["k_cs_final"] = dhf_rows["k_cs_dhf"]
    dhf_rows["k_de_final"] = dhf_rows["k_de_dhf"]
    dhf_rows["mbpt_order3_frac_est"] = 0.0

    rpa_rows = coeff_rpa.copy()
    rpa_rows["correlation_level"] = "rpa"
    rpa_rows["k_cs_final"] = rpa_rows["k_cs_rpa"]
    rpa_rows["k_de_final"] = rpa_rows["k_de_rpa"]
    rpa_rows["mbpt_order3_frac_est"] = 0.0

    mbpt_rows = coeff_mbpt.copy()
    mbpt_rows["correlation_level"] = "mbpt2"
    mbpt_rows["k_cs_final"] = mbpt_rows["k_cs_mbpt2"]
    mbpt_rows["k_de_final"] = mbpt_rows["k_de_mbpt2"]

    all_rows = pd.concat([dhf_rows, rpa_rows, mbpt_rows], ignore_index=True, sort=False)
    all_rows = all_rows.sort_values(["system", "nuclear_model", "n_max", "correlation_level"]).reset_index(drop=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_rows.to_csv(out, index=False)

    payload = dict(summary)
    payload["rows"] = int(len(all_rows))
    payload["coeff_table"] = str(out)
    if args.summary:
        s = Path(args.summary)
        s.parent.mkdir(parents=True, exist_ok=True)
        s.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {s}")
    print(f"Wrote {out}")


def cmd_uq_report(args: argparse.Namespace) -> None:
    coeff_df = pd.read_csv(args.coeff_table)
    report = summarize_from_coeff_scan(coeff_df)
    payload = {
        "total_frac": report.total_frac,
        "dominant_component": report.dominant_component,
        "components": report.components,
    }
    _write_optional_json(payload, args.output)


def cmd_global_fit(args: argparse.Namespace) -> None:
    summary, used = summarize_global_fit(
        experiment_pattern=args.experiment_pattern,
        coeff_table=args.coeff_table,
        nuclear_model=args.nuclear_model,
        n_max=args.n_max,
        ci_level=args.ci_level,
        blind_tag=args.blind_tag,
        covariance_table=args.covariance_table,
        fit_mode=args.fit_mode,
    )
    if args.used_rows_output:
        p = Path(args.used_rows_output)
        p.parent.mkdir(parents=True, exist_ok=True)
        used.to_csv(p, index=False)
        summary["used_rows_table"] = str(p)
    _write_optional_json(summary, args.output)


def cmd_literature_compare(args: argparse.Namespace) -> None:
    payload = summarize_literature_comparison(
        fit_summary_path=args.fit_summary,
        prior_bounds_path=args.prior_bounds,
        parameter=args.parameter,
        fit_mode=args.fit_mode,
        normalize_to_fit_ci=args.normalize_to_fit_ci,
    )
    _write_optional_json(payload, args.output)


def cmd_sota_audit(args: argparse.Namespace) -> None:
    payload = summarize_sota_audit(
        fit_summary_path=args.fit_summary,
        uq_summary_path=args.uq_summary,
        prior_bounds_path=args.prior_bounds,
        parameter=args.parameter,
        fit_mode=args.fit_mode,
        safety_factor=args.safety_factor,
        uq_policy=args.uq_policy,
    )
    _write_optional_json(payload, args.output)


def cmd_novelty_gate(args: argparse.Namespace) -> None:
    fit_summary = load_json(args.fit_summary)
    uq_summary = load_json(args.uq_summary)
    benchmark_summary = load_json(args.benchmark_summary)
    prereg = load_json(args.prereg_card)
    payload = evaluate_novelty_gate(
        fit_summary=fit_summary,
        uq_summary=uq_summary,
        benchmark_summary=benchmark_summary,
        prereg_card=prereg,
    )
    _write_optional_json(payload, args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hydrogen-edm")
    sub = parser.add_subparsers(dest="command", required=True)

    p_basis = sub.add_parser("basis", help="Build and summarize |n l m> basis")
    p_basis.add_argument("--n-max", type=int, default=6)
    p_basis.add_argument("--z", type=int, default=1)
    p_basis.add_argument("--m-filter", type=int, nargs="*", default=None)
    p_basis.add_argument("--output", type=str, default=None)
    p_basis.set_defaults(func=cmd_basis)

    p_stark = sub.add_parser("stark", help="Run Stark benchmarks")
    p_stark.add_argument("--n-max", type=int, default=14)
    p_stark.add_argument("--z", type=int, default=1)
    p_stark.add_argument("--e-field", type=float, default=1e-4)
    p_stark.add_argument("--output", type=str, default=None)
    p_stark.set_defaults(func=cmd_stark)

    p_pt = sub.add_parser("pt-edm", help="Compute toy CP/T-odd EDM proxy")
    p_pt.add_argument("--n-max", type=int, default=12)
    p_pt.add_argument("--z", type=int, default=1)
    p_pt.add_argument("--g-pt", type=float, default=5e-4)
    p_pt.add_argument("--sigma", type=float, default=0.35)
    p_pt.add_argument("--pt-profile", type=str, default="gaussian", choices=["gaussian", "yukawa"])
    p_pt.add_argument("--e-field", type=float, default=0.0)
    p_pt.add_argument("--output", type=str, default=None)
    p_pt.set_defaults(func=cmd_pt_edm)

    p_levels = sub.add_parser("levels", help="Diagonalize and output low-lying energies/dipoles")
    p_levels.add_argument("--n-max", type=int, default=8)
    p_levels.add_argument("--z", type=int, default=1)
    p_levels.add_argument("--e-field", type=float, default=0.0)
    p_levels.add_argument("--g-pt", type=float, default=0.0)
    p_levels.add_argument("--sigma", type=float, default=0.35)
    p_levels.add_argument("--pt-profile", type=str, default="gaussian", choices=["gaussian", "yukawa"])
    p_levels.add_argument("--m-filter", type=int, nargs="*", default=None)
    p_levels.add_argument("--num-levels", type=int, default=8)
    p_levels.add_argument("--output", type=str, default=None)
    p_levels.set_defaults(func=cmd_levels)

    p_scan = sub.add_parser("scan", help="Scan EDM over basis cutoffs")
    p_scan.add_argument("--n-max-list", type=str, default="4,6,8,10,12")
    p_scan.add_argument("--z", type=int, default=1)
    p_scan.add_argument("--g-pt", type=float, default=5e-4)
    p_scan.add_argument("--sigma", type=float, default=0.35)
    p_scan.add_argument("--pt-profile", type=str, default="gaussian", choices=["gaussian", "yukawa"])
    p_scan.add_argument("--output", type=str, required=True)
    p_scan.set_defaults(func=cmd_scan)

    p_fig = sub.add_parser("make-figures", help="Regenerate all required figures")
    p_fig.add_argument("--output-dir", type=str, default="paper/figs")
    p_fig.add_argument("--output", type=str, default=None)
    p_fig.set_defaults(func=cmd_make_figures)

    p_dirac = sub.add_parser("dirac-sps", help="One-electron Dirac-SPS EDM model")
    p_dirac.add_argument("--n-max", type=int, default=6)
    p_dirac.add_argument("--z", type=int, default=30)
    p_dirac.add_argument("--c-s", type=float, default=1e-4)
    p_dirac.add_argument("--sigma", type=float, default=0.2)
    p_dirac.add_argument("--nuclear-profile", type=str, default="gaussian", choices=["gaussian", "yukawa"])
    p_dirac.add_argument("--small-component-scale", type=float, default=1.0)
    p_dirac.add_argument("--e-field", type=float, default=0.0)
    p_dirac.add_argument("--m-j-filter", type=float, nargs="*", default=None)
    p_dirac.add_argument("--output", type=str, default=None)
    p_dirac.set_defaults(func=cmd_dirac_sps)

    p_many = sub.add_parser("many-electron", help="Independent-particle many-electron EDM proxy")
    p_many.add_argument("--n-max", type=int, default=8)
    p_many.add_argument("--z", type=int, default=11)
    p_many.add_argument("--config", type=str, default="sodium_like")
    p_many.add_argument("--g-pt", type=float, default=5e-4)
    p_many.add_argument("--sigma", type=float, default=0.35)
    p_many.add_argument("--pt-profile", type=str, default="gaussian", choices=["gaussian", "yukawa"])
    p_many.add_argument("--e-field", type=float, default=0.0)
    p_many.add_argument("--output", type=str, default=None)
    p_many.set_defaults(func=cmd_many_electron)

    p_dhf = sub.add_parser("dhf-benchmark", help="Run DHF-like benchmark/calibration gate on Cs,Tl,Fr")
    p_dhf.add_argument("--systems", type=str, default="Cs,Tl,Fr")
    p_dhf.add_argument("--n-max-list", type=str, default="4,6,8")
    p_dhf.add_argument("--nuclear-model-list", type=str, default="fermi,gaussian")
    p_dhf.add_argument("--data-dir", type=str, default="data/experiments")
    p_dhf.add_argument("--calibration-threshold", type=float, default=0.12)
    p_dhf.add_argument("--sigma", type=float, default=0.12)
    p_dhf.add_argument("--coeff-output", type=str, default=None)
    p_dhf.add_argument("--output", type=str, default=None)
    p_dhf.set_defaults(func=cmd_dhf_benchmark)

    p_coeff = sub.add_parser("cpv-coeff-scan", help="Build DHF/RPA/MBPT2 coefficient table for C_S and d_e")
    p_coeff.add_argument("--systems", type=str, default="Cs,Tl,Fr")
    p_coeff.add_argument("--n-max-list", type=str, default="4,6,8")
    p_coeff.add_argument("--nuclear-model-list", type=str, default="fermi,gaussian")
    p_coeff.add_argument("--data-dir", type=str, default="data/experiments")
    p_coeff.add_argument("--calibration-threshold", type=float, default=0.12)
    p_coeff.add_argument("--sigma", type=float, default=0.12)
    p_coeff.add_argument("--output", type=str, required=True)
    p_coeff.add_argument("--summary", type=str, default=None)
    p_coeff.set_defaults(func=cmd_cpv_coeff_scan)

    p_uq = sub.add_parser("uq-report", help="Build uncertainty decomposition from coefficient scan")
    p_uq.add_argument("--coeff-table", type=str, required=True)
    p_uq.add_argument("--output", type=str, default=None)
    p_uq.set_defaults(func=cmd_uq_report)

    p_fit = sub.add_parser("global-fit", help="Joint C_S,d_e fit using experiment tables and coefficient scan")
    p_fit.add_argument("--experiment-pattern", type=str, default="data/literature/gaul_berger_2024_former_experiments.csv")
    p_fit.add_argument("--coeff-table", type=str, required=True)
    p_fit.add_argument("--covariance-table", type=str, default=None)
    p_fit.add_argument("--nuclear-model", type=str, default="fermi")
    p_fit.add_argument("--n-max", type=int, default=None)
    p_fit.add_argument("--ci-level", type=float, default=0.95)
    p_fit.add_argument("--blind-tag", type=str, default=None)
    p_fit.add_argument("--fit-mode", type=str, default="joint", choices=["joint", "cs-only", "de-only"])
    p_fit.add_argument("--used-rows-output", type=str, default=None)
    p_fit.add_argument("--output", type=str, default=None)
    p_fit.set_defaults(func=cmd_global_fit)

    p_lit = sub.add_parser("literature-compare", help="Compare fitted bound against literature-referenced prior bounds")
    p_lit.add_argument("--fit-summary", type=str, required=True)
    p_lit.add_argument("--prior-bounds", type=str, default="data/literature/prior_bounds.csv")
    p_lit.add_argument("--parameter", type=str, default="C_S")
    p_lit.add_argument("--fit-mode", type=str, default="joint", choices=["joint", "cs-only", "de-only"])
    p_lit.add_argument("--normalize-to-fit-ci", action=argparse.BooleanOptionalAction, default=True)
    p_lit.add_argument("--output", type=str, default=None)
    p_lit.set_defaults(func=cmd_literature_compare)

    p_audit = sub.add_parser("sota-audit", help="Conservative SOTA audit with UQ-inflated bound")
    p_audit.add_argument("--fit-summary", type=str, required=True)
    p_audit.add_argument("--uq-summary", type=str, required=True)
    p_audit.add_argument("--prior-bounds", type=str, default="data/literature/prior_bounds.csv")
    p_audit.add_argument("--parameter", type=str, default="C_S")
    p_audit.add_argument("--fit-mode", type=str, default="joint", choices=["joint", "cs-only", "de-only"])
    p_audit.add_argument("--safety-factor", type=float, default=1.0)
    p_audit.add_argument("--uq-policy", type=str, default="auto", choices=["auto", "full", "fit-only"])
    p_audit.add_argument("--output", type=str, default=None)
    p_audit.set_defaults(func=cmd_sota_audit)

    p_gate = sub.add_parser("novelty-gate", help="Evaluate preregistered novelty gate")
    p_gate.add_argument("--fit-summary", type=str, required=True)
    p_gate.add_argument("--uq-summary", type=str, required=True)
    p_gate.add_argument("--benchmark-summary", type=str, required=True)
    p_gate.add_argument("--prereg-card", type=str, default="paper/prl_claim_preregistration.json")
    p_gate.add_argument("--output", type=str, default=None)
    p_gate.set_defaults(func=cmd_novelty_gate)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
