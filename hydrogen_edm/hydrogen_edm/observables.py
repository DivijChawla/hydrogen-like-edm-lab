"""Derived observables: polarizability, dipoles, Stark benchmarks, EDM proxies."""

from __future__ import annotations

import numpy as np

from .basis_nonrel import NonRelBasis, NLmState, build_nlm_basis
from .hamiltonian import build_h0, build_hamiltonian
from .operators import build_toy_pt_matrix, build_z_matrix
from .pt_profiles import PTProfile
from .solver import adiabatic_index, diagonalize, induced_dipole_from_mixing, second_order_energy_shift


def expectation(vec: np.ndarray, op: np.ndarray) -> float:
    # einsum avoids platform-specific BLAS warnings seen with op @ vec in some environments.
    value = np.einsum("i,ij,j->", np.conjugate(vec), op, vec)
    return float(np.real(value))


def induced_dipole(vec: np.ndarray, z_op: np.ndarray) -> float:
    """d = - <z> in atomic units."""

    return -expectation(vec, z_op)


def find_state_index(basis: NonRelBasis, state: NLmState) -> int:
    return basis.index[state]


def ground_1s_index(basis: NonRelBasis) -> int:
    return find_state_index(basis, NLmState(n=1, l=0, m=0))


def polarizability_for_state(
    basis: NonRelBasis,
    z_op: np.ndarray,
    target_index: int,
) -> float:
    """alpha from second-order Stark shift: DeltaE = -1/2 alpha E^2."""

    h0 = build_h0(basis, sparse_out=False)
    energies = np.diag(h0)
    # For V = -E z, second order shift at E=1 is S = sum |z|^2/(E0-En).
    shift = second_order_energy_shift(energies, -z_op, target_index)
    return float(-2.0 * shift)


def polarizability_1s_discrete(basis: NonRelBasis, z_op: np.ndarray) -> float:
    return polarizability_for_state(basis, z_op, ground_1s_index(basis))


def polarizability_1s_exact(z_nuc: float = 1.0) -> float:
    """Exact 1s polarizability including bound + continuum states."""

    return 4.5 / (z_nuc**4)


def polarizability_1s(basis: NonRelBasis, z_op: np.ndarray) -> float:
    """Backward-compatible alias for the discrete bound-state sum."""

    return polarizability_1s_discrete(basis, z_op)


def pt_induced_edm_perturbative(
    basis: NonRelBasis,
    *,
    g_pt: float,
    sigma: float,
    pt_profile: PTProfile = "gaussian",
    target_index: int | None = None,
) -> float:
    """First-order EDM from toy CP/T-odd mixing at zero external E."""

    z_op = build_z_matrix(basis)
    h_pt = build_toy_pt_matrix(basis, g_pt=g_pt, sigma=sigma, profile=pt_profile)
    energies = np.diag(build_h0(basis))
    idx = ground_1s_index(basis) if target_index is None else target_index
    return induced_dipole_from_mixing(energies, z_op, h_pt, idx)


def pt_induced_edm_diagonalized(
    basis: NonRelBasis,
    *,
    g_pt: float,
    sigma: float,
    pt_profile: PTProfile = "gaussian",
    e_field: float = 0.0,
    target_index: int | None = None,
) -> float:
    """EDM proxy from direct diagonalization: d = -<z> for adiabatic ground state."""

    z_op = build_z_matrix(basis)
    h = build_hamiltonian(basis, e_field=e_field, g_pt=g_pt, sigma=sigma, pt_profile=pt_profile)
    evals, evecs = diagonalize(h)

    ref_idx = ground_1s_index(basis) if target_index is None else target_index
    eig_idx = adiabatic_index(evecs, ref_idx)
    vec = evecs[:, eig_idx]
    return induced_dipole(vec, z_op)


def stark_n2_expected_shifts(e_field: float, *, z_nuc: float = 1.0) -> np.ndarray:
    """Analytic first-order shifts for n=2 manifold in hydrogenic atom.

    For m=0 block (2s,2p0), shifts are +-3E/Z. For m=+-1 states, shift is 0.
    """

    delta = 3.0 * e_field / z_nuc
    return np.array([-delta, 0.0, 0.0, delta], dtype=float)


def n2_stark_numeric_shifts(e_field: float, *, z_nuc: int = 1) -> np.ndarray:
    """Numerically diagonalize n=2-only basis and return energy shifts."""

    basis = build_nlm_basis(n_max=2, z_nuc=z_nuc)
    h0 = build_h0(basis)
    h = build_hamiltonian(basis, e_field=e_field, g_pt=0.0)

    evals0, _ = diagonalize(h0)
    evals, _ = diagonalize(h)

    e_n2 = -(z_nuc**2) / 8.0
    idx0 = np.where(np.isclose(evals0, e_n2, atol=1e-12))[0]
    idx = np.where(np.isclose(evals, e_n2, atol=5e-3))[0]

    # For finite field, pick 4 levels nearest the unperturbed n=2 energy.
    if len(idx) != 4:
        order = np.argsort(np.abs(evals - e_n2))[:4]
    else:
        order = idx

    selected = np.sort(evals[order])
    return selected - e_n2
