"""Figure generation for validation and CP/T-odd scans."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .basis_nonrel import build_nlm_basis
from .hamiltonian import build_h0, build_hamiltonian
from .observables import (
    ground_1s_index,
    n2_stark_numeric_shifts,
    polarizability_1s_discrete,
    polarizability_1s_exact,
    pt_induced_edm_diagonalized,
    pt_induced_edm_perturbative,
    stark_n2_expected_shifts,
)
from .operators import build_z_matrix
from .solver import adiabatic_index, diagonalize


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def generate_stark_validation_figure(output_dir: str | Path) -> dict[str, float]:
    out_dir = Path(output_dir)
    _ensure_dir(out_dir)

    # n=2 Stark splitting benchmark
    fields = np.linspace(0.0, 4e-4, 31)
    numeric = np.array([n2_stark_numeric_shifts(f, z_nuc=1) for f in fields])
    analytic = np.array([stark_n2_expected_shifts(f, z_nuc=1) for f in fields])

    # Ground-state polarizability benchmark
    basis = build_nlm_basis(n_max=14, z_nuc=1)
    z_op = build_z_matrix(basis)
    alpha_sum = polarizability_1s_discrete(basis, z_op)
    alpha_exact = polarizability_1s_exact(1)

    h0 = build_h0(basis)
    e0, v0 = diagonalize(h0)
    ref_idx = ground_1s_index(basis)
    gs0_idx = adiabatic_index(v0, ref_idx)
    e_gs0 = e0[gs0_idx]

    fields_pol = np.linspace(0.0, 3e-3, 15)
    shifts = []
    for f in fields_pol:
        h = build_hamiltonian(basis, e_field=f, g_pt=0.0)
        e, v = diagonalize(h)
        idx = adiabatic_index(v, ref_idx)
        shifts.append(e[idx] - e_gs0)
    shifts = np.array(shifts)

    slope, _ = np.polyfit(fields_pol**2, shifts, deg=1)
    alpha_fit = -2.0 * slope

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    labels = [r"$\Delta E_1$", r"$\Delta E_2$", r"$\Delta E_3$", r"$\Delta E_4$"]
    for i in range(4):
        ax.plot(fields, numeric[:, i], lw=2, label=f"numeric {labels[i]}")
        ax.plot(fields, analytic[:, i], "--", lw=1)
    ax.set_xlabel("Electric field E (a.u.)")
    ax.set_ylabel(r"n=2 shift $\Delta E$ (a.u.)")
    ax.set_title("n=2 Stark splitting")
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    ax2.plot(fields_pol**2, shifts, "o", label="Diagonalization")
    ax2.plot(fields_pol**2, slope * fields_pol**2, "-", label=f"fit: alpha={alpha_fit:.4f}")
    ax2.set_xlabel(r"$E^2$ (a.u.)")
    ax2.set_ylabel(r"$\Delta E_{1s}$ (a.u.)")
    ax2.set_title("Ground-state polarizability")
    ax2.text(
        0.02,
        0.05,
        f"bound-state alpha = {alpha_sum:.4f}\nexact alpha(1s) = {alpha_exact:.4f}",
        transform=ax2.transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
    )
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig_path = out_dir / "stark_validation.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    return {
        "alpha_sum": float(alpha_sum),
        "alpha_fit": float(alpha_fit),
        "alpha_exact": float(alpha_exact),
        "figure": str(fig_path),
    }


def generate_pt_convergence_figure(
    output_dir: str | Path,
    *,
    g_pt: float = 5e-4,
    sigma: float = 0.35,
) -> dict[str, str]:
    out_dir = Path(output_dir)
    _ensure_dir(out_dir)

    n_grid = np.arange(4, 15)
    d_pert = []
    d_diag = []

    for n_max in n_grid:
        basis = build_nlm_basis(n_max=n_max, z_nuc=1, m_filter=[0])
        d_pert.append(pt_induced_edm_perturbative(basis, g_pt=g_pt, sigma=sigma))
        d_diag.append(pt_induced_edm_diagonalized(basis, g_pt=g_pt, sigma=sigma, e_field=0.0))

    d_pert = np.array(d_pert)
    d_diag = np.array(d_diag)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(n_grid, d_pert, "o-", lw=2, label="Perturbative sum")
    ax.plot(n_grid, d_diag, "s--", lw=2, label="Direct diagonalization")
    ax.set_xlabel(r"Basis cutoff $n_{\max}$ (m=0 sector)")
    ax.set_ylabel(r"EDM proxy $d_{atom}$ (a.u.)")
    ax.set_title(r"Toy CP/T-odd signal convergence ($H_{PT}=g_{PT}\rho_\sigma z$)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    fig_path = out_dir / "pt_convergence.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    return {
        "figure": str(fig_path),
        "final_d_pert": f"{d_pert[-1]:.6e}",
        "final_d_diag": f"{d_diag[-1]:.6e}",
    }


def generate_scaling_figure(
    output_dir: str | Path,
    *,
    n_max: int = 12,
    g_pt_ref: float = 5e-4,
) -> dict[str, str]:
    out_dir = Path(output_dir)
    _ensure_dir(out_dir)

    z_values = np.arange(1, 9)
    d_sigma_large = []
    d_sigma_small = []

    for z in z_values:
        basis = build_nlm_basis(n_max=n_max, z_nuc=int(z), m_filter=[0])
        d_sigma_large.append(pt_induced_edm_perturbative(basis, g_pt=g_pt_ref, sigma=0.35))
        d_sigma_small.append(pt_induced_edm_perturbative(basis, g_pt=g_pt_ref, sigma=0.08))

    g_values = np.logspace(-6, -2, 21)
    d_vs_g = []
    basis_g = build_nlm_basis(n_max=n_max, z_nuc=1, m_filter=[0])
    for g in g_values:
        d_vs_g.append(pt_induced_edm_perturbative(basis_g, g_pt=float(g), sigma=0.35))

    d_sigma_large = np.array(d_sigma_large)
    d_sigma_small = np.array(d_sigma_small)
    d_vs_g = np.array(d_vs_g)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(z_values, d_sigma_large, "o-", lw=2, label=r"finite size $\sigma=0.35$")
    ax.plot(z_values, d_sigma_small, "s--", lw=2, label=r"near-pointlike $\sigma=0.08$")
    ax.set_xlabel("Nuclear charge Z")
    ax.set_ylabel(r"$d_{atom}$ (a.u.)")
    ax.set_title(r"Toy EDM scaling with $Z$")
    ax.grid(alpha=0.25)
    ax.legend()

    ax2 = axes[1]
    ax2.loglog(g_values, np.abs(d_vs_g), "o-", lw=2)
    # Visual linear scaling guide anchored at the first point.
    guide = np.abs(d_vs_g[0]) * (g_values / g_values[0])
    ax2.loglog(g_values, guide, "k--", lw=1, label=r"$\propto g_{PT}$")
    ax2.set_xlabel(r"Coupling $g_{PT}$")
    ax2.set_ylabel(r"$|d_{atom}|$ (a.u.)")
    ax2.set_title("Coupling dependence")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend()

    fig.tight_layout()
    fig_path = out_dir / "scaling_z_and_coupling.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)

    return {
        "figure": str(fig_path),
        "d_z1": f"{d_sigma_large[0]:.6e}",
        "d_z8": f"{d_sigma_large[-1]:.6e}",
    }


def make_all_figures(output_dir: str | Path) -> dict[str, dict[str, str | float]]:
    out = {}
    out["stark_validation"] = generate_stark_validation_figure(output_dir)
    out["pt_convergence"] = generate_pt_convergence_figure(output_dir)
    out["scaling"] = generate_scaling_figure(output_dir)
    return out
