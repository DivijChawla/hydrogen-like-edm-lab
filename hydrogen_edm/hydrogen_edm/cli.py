"""Command line interface for Hydrogen-like EDM Lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .basis_nonrel import basis_summary, build_nlm_basis
from .hamiltonian import build_hamiltonian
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
from .solver import diagonalize


def _parse_nmax_list(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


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
    d_pert = pt_induced_edm_perturbative(basis, g_pt=args.g_pt, sigma=args.sigma)
    d_diag = pt_induced_edm_diagonalized(
        basis,
        g_pt=args.g_pt,
        sigma=args.sigma,
        e_field=args.e_field,
    )
    payload = {
        "Z": args.z,
        "n_max": args.n_max,
        "g_pt": args.g_pt,
        "sigma": args.sigma,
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
                "edm_perturbative": pt_induced_edm_perturbative(basis, g_pt=args.g_pt, sigma=args.sigma),
                "edm_diagonalized": pt_induced_edm_diagonalized(basis, g_pt=args.g_pt, sigma=args.sigma),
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
    p_pt.add_argument("--e-field", type=float, default=0.0)
    p_pt.add_argument("--output", type=str, default=None)
    p_pt.set_defaults(func=cmd_pt_edm)

    p_levels = sub.add_parser("levels", help="Diagonalize and output low-lying energies/dipoles")
    p_levels.add_argument("--n-max", type=int, default=8)
    p_levels.add_argument("--z", type=int, default=1)
    p_levels.add_argument("--e-field", type=float, default=0.0)
    p_levels.add_argument("--g-pt", type=float, default=0.0)
    p_levels.add_argument("--sigma", type=float, default=0.35)
    p_levels.add_argument("--m-filter", type=int, nargs="*", default=None)
    p_levels.add_argument("--num-levels", type=int, default=8)
    p_levels.add_argument("--output", type=str, default=None)
    p_levels.set_defaults(func=cmd_levels)

    p_scan = sub.add_parser("scan", help="Scan EDM over basis cutoffs")
    p_scan.add_argument("--n-max-list", type=str, default="4,6,8,10,12")
    p_scan.add_argument("--z", type=int, default=1)
    p_scan.add_argument("--g-pt", type=float, default=5e-4)
    p_scan.add_argument("--sigma", type=float, default=0.35)
    p_scan.add_argument("--output", type=str, required=True)
    p_scan.set_defaults(func=cmd_scan)

    p_fig = sub.add_parser("make-figures", help="Regenerate all required figures")
    p_fig.add_argument("--output-dir", type=str, default="paper/figs")
    p_fig.add_argument("--output", type=str, default=None)
    p_fig.set_defaults(func=cmd_make_figures)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
