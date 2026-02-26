"""Hamiltonian assembly utilities."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .basis_nonrel import NonRelBasis
from .operators import build_stark_matrix, build_toy_pt_matrix
from .pt_profiles import PTProfile


def hydrogen_energy_au(n: int, z_nuc: float) -> float:
    """Unperturbed non-relativistic hydrogen-like level in Hartree."""

    return -(z_nuc**2) / (2.0 * n**2)


def build_h0(basis: NonRelBasis, *, sparse_out: bool = False):
    """Diagonal H0 matrix in the basis ordering."""

    diag = np.array([hydrogen_energy_au(s.n, basis.z_nuc) for s in basis.states], dtype=float)
    if sparse_out:
        return sparse.diags(diag, offsets=0, dtype=float, format="csr")
    return np.diag(diag)


def build_hamiltonian(
    basis: NonRelBasis,
    *,
    e_field: float = 0.0,
    g_pt: float = 0.0,
    sigma: float = 0.35,
    pt_profile: PTProfile = "gaussian",
    sparse_out: bool = False,
):
    """Build H = H0 + H_Stark + H_PT in atomic units."""

    if sparse_out:
        h = build_h0(basis, sparse_out=True)
        if e_field != 0.0:
            h = h + build_stark_matrix(basis, e_field, sparse_out=True)
        if g_pt != 0.0:
            h = h + build_toy_pt_matrix(basis, g_pt, sigma=sigma, profile=pt_profile, sparse_out=True)
        return h.tocsr()

    h = build_h0(basis, sparse_out=False)
    if e_field != 0.0:
        h = h + build_stark_matrix(basis, e_field, sparse_out=False)
    if g_pt != 0.0:
        h = h + build_toy_pt_matrix(basis, g_pt, sigma=sigma, profile=pt_profile, sparse_out=False)
    return h
