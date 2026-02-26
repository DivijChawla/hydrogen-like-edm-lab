#!/usr/bin/env python3
"""Independent finite-difference cross-checks for core hydrogenic observables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.hamiltonian import hydrogen_energy_au
from hydrogen_edm.independent_fd import (
    alpha_1s_from_fd,
    solve_radial_spectrum,
    z_element_from_fd,
)
from hydrogen_edm.observables import polarizability_1s_discrete, polarizability_1s_exact
from hydrogen_edm.operators import build_z_matrix, z_matrix_element


def _find_state(basis, n: int, l: int, m: int):
    for s in basis.states:
        if (s.n, s.l, s.m) == (n, l, m):
            return s
    raise ValueError(f"State (n,l,m)=({n},{l},{m}) not found")


def _rel_err(val: float, ref: float) -> float:
    return float(abs(val - ref) / max(abs(ref), 1e-15))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/independent_crosscheck")
    p.add_argument("--z", type=float, default=1.0)
    p.add_argument("--r-max", type=float, default=120.0)
    p.add_argument("--n-grid", type=int, default=4000)
    p.add_argument("--n-states-p", type=int, default=80)
    p.add_argument("--basis-nmax-discrete", type=int, default=14)
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    spec_s = solve_radial_spectrum(
        l=0,
        z_nuc=args.z,
        r_max=args.r_max,
        n_grid=args.n_grid,
        n_states=1,
    )
    spec_p = solve_radial_spectrum(
        l=1,
        z_nuc=args.z,
        r_max=args.r_max,
        n_grid=args.n_grid,
        n_states=args.n_states_p,
    )

    e_1s_fd = float(spec_s.energies[0])
    e_2p_fd = float(spec_p.energies[0])
    e_3p_fd = float(spec_p.energies[1])
    e_1s_exact = hydrogen_energy_au(1, args.z)
    e_2p_exact = hydrogen_energy_au(2, args.z)
    e_3p_exact = hydrogen_energy_au(3, args.z)

    basis = build_nlm_basis(n_max=3, z_nuc=args.z, m_filter=[0])
    s_1s = _find_state(basis, 1, 0, 0)
    s_2p = _find_state(basis, 2, 1, 0)
    s_3p = _find_state(basis, 3, 1, 0)

    z_1s2p_fd = z_element_from_fd(spec_s, 0, 0, spec_p, 0, 0)
    z_1s3p_fd = z_element_from_fd(spec_s, 0, 0, spec_p, 1, 0)
    z_1s2p_analytic = z_matrix_element(s_1s, s_2p, args.z)
    z_1s3p_analytic = z_matrix_element(s_1s, s_3p, args.z)

    alpha_fd_bound = alpha_1s_from_fd(spec_s=spec_s, spec_p=spec_p, include_positive_energy=False)
    alpha_fd_all = alpha_1s_from_fd(spec_s=spec_s, spec_p=spec_p, include_positive_energy=True)

    basis_discrete = build_nlm_basis(n_max=args.basis_nmax_discrete, z_nuc=args.z, m_filter=[0])
    z_discrete = build_z_matrix(basis_discrete)
    alpha_discrete_ref = float(polarizability_1s_discrete(basis_discrete, z_discrete))
    alpha_exact_ref = float(polarizability_1s_exact(args.z))

    cumulative_all = []
    cumulative_bound = []
    running_all = 0.0
    running_bound = 0.0
    for j, e_j in enumerate(spec_p.energies):
        z_1j = z_element_from_fd(spec_s, 0, 0, spec_p, j, 0)
        term = 2.0 * (z_1j**2) / (float(e_j) - e_1s_fd)
        running_all += term
        if e_j < 0.0:
            running_bound += term
        cumulative_all.append(running_all)
        cumulative_bound.append(running_bound)

    idx = np.arange(1, len(cumulative_all) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(idx, cumulative_bound, lw=2, label="FD bound-only cumulative")
    ax.plot(idx, cumulative_all, lw=2, label="FD bound+box-continuum cumulative")
    ax.axhline(alpha_discrete_ref, color="tab:green", ls="--", label="Analytic discrete reference")
    ax.axhline(alpha_exact_ref, color="k", ls=":", label="Exact (bound+continuum)")
    ax.set_xlabel("Included p-state index (FD box basis)")
    ax.set_ylabel("alpha(1s)")
    ax.set_title("Independent FD cross-check of polarizability convergence")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = fig_dir / "fd_alpha_cumulative.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    gates = {
        "energy_1s_abs_err": {
            "value": abs(e_1s_fd - e_1s_exact),
            "criterion": "< 2e-3",
            "pass": abs(e_1s_fd - e_1s_exact) < 2e-3,
        },
        "energy_2p_abs_err": {
            "value": abs(e_2p_fd - e_2p_exact),
            "criterion": "< 2e-3",
            "pass": abs(e_2p_fd - e_2p_exact) < 2e-3,
        },
        "z_1s2p_rel_err": {
            "value": _rel_err(abs(z_1s2p_fd), abs(z_1s2p_analytic)),
            "criterion": "< 2e-2",
            "pass": _rel_err(abs(z_1s2p_fd), abs(z_1s2p_analytic)) < 2e-2,
        },
        "z_1s3p_rel_err": {
            "value": _rel_err(abs(z_1s3p_fd), abs(z_1s3p_analytic)),
            "criterion": "< 3e-2",
            "pass": _rel_err(abs(z_1s3p_fd), abs(z_1s3p_analytic)) < 3e-2,
        },
        "alpha_total_rel_err": {
            "value": _rel_err(alpha_fd_all, alpha_exact_ref),
            "criterion": "< 2e-2",
            "pass": _rel_err(alpha_fd_all, alpha_exact_ref) < 2e-2,
        },
        "alpha_bound_rel_err": {
            "value": _rel_err(alpha_fd_bound, alpha_discrete_ref),
            "criterion": "< 2.5e-2",
            "pass": _rel_err(alpha_fd_bound, alpha_discrete_ref) < 2.5e-2,
        },
    }
    all_pass = all(v["pass"] for v in gates.values())

    summary = {
        "config": {
            "z": args.z,
            "r_max": args.r_max,
            "n_grid": args.n_grid,
            "n_states_p": args.n_states_p,
            "basis_nmax_discrete": args.basis_nmax_discrete,
        },
        "energies": {
            "fd": {"1s": e_1s_fd, "2p": e_2p_fd, "3p": e_3p_fd},
            "exact": {"1s": e_1s_exact, "2p": e_2p_exact, "3p": e_3p_exact},
        },
        "dipoles_abs": {
            "fd": {"1s_2p_m0": abs(z_1s2p_fd), "1s_3p_m0": abs(z_1s3p_fd)},
            "analytic": {"1s_2p_m0": abs(z_1s2p_analytic), "1s_3p_m0": abs(z_1s3p_analytic)},
        },
        "polarizability": {
            "fd_bound_only": alpha_fd_bound,
            "fd_bound_plus_box_continuum": alpha_fd_all,
            "analytic_discrete_reference": alpha_discrete_ref,
            "analytic_exact_reference": alpha_exact_ref,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "figure": str(fig_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Independent FD Cross-Check",
        "",
        "This audit compares an independent finite-difference radial solver against analytic matrix-element machinery.",
        "",
        f"- Overall status: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Gates",
    ]
    for k, v in gates.items():
        md_lines.append(
            f"- `{k}`: {'PASS' if v['pass'] else 'FAIL'} (value={float(v['value']):.6e}, criterion {v['criterion']})"
        )
    md_lines.extend(["", "## Figure", f"- `{fig_path}`"])
    (out_dir / "claim_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
