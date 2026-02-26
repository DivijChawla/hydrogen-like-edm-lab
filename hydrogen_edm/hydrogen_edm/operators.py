"""Operator matrix construction: dipole z and toy CP/T-odd interaction."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .angular import cos_theta_matrix_element
from .basis_nonrel import NonRelBasis
from .pt_profiles import PTProfile
from .radial import radial_moment, radial_moment_gaussian_profile, radial_moment_yukawa_profile


def z_matrix_element(i_state, j_state, z_nuc: float) -> float:
    """<i| z |j> where z = r cos(theta), in atomic units."""

    ang = cos_theta_matrix_element(i_state.l, i_state.m, j_state.l, j_state.m)
    if ang == 0.0:
        return 0.0
    rad = radial_moment(
        i_state.n,
        i_state.l,
        j_state.n,
        j_state.l,
        power=3,
        z_nuc=z_nuc,
    )
    return ang * rad


def toy_pt_matrix_element(
    i_state,
    j_state,
    sigma: float,
    z_nuc: float,
    *,
    profile: PTProfile = "gaussian",
) -> float:
    """Toy P,T-odd matrix element for H_PT = g_PT * rho_sigma(r) * z."""

    ang = cos_theta_matrix_element(i_state.l, i_state.m, j_state.l, j_state.m)
    if ang == 0.0:
        return 0.0
    if profile == "gaussian":
        rad = radial_moment_gaussian_profile(
            i_state.n,
            i_state.l,
            j_state.n,
            j_state.l,
            power=3,
            sigma=sigma,
            z_nuc=z_nuc,
        )
    elif profile == "yukawa":
        rad = radial_moment_yukawa_profile(
            i_state.n,
            i_state.l,
            j_state.n,
            j_state.l,
            power=3,
            sigma=sigma,
            z_nuc=z_nuc,
        )
    else:
        raise ValueError(f"Unknown PT profile: {profile}")
    return ang * rad


def build_z_matrix(basis: NonRelBasis, *, sparse_out: bool = False):
    """Dense/sparse z operator matrix in basis ordering."""

    dim = len(basis)
    mat = sparse.lil_matrix((dim, dim), dtype=float) if sparse_out else np.zeros((dim, dim), dtype=float)

    for i, si in enumerate(basis.states):
        for j in range(i, dim):
            sj = basis.states[j]
            val = z_matrix_element(si, sj, basis.z_nuc)
            if val == 0.0:
                continue
            mat[i, j] = val
            mat[j, i] = val

    return mat.tocsr() if sparse_out else mat


def build_stark_matrix(basis: NonRelBasis, e_field: float, *, sparse_out: bool = False):
    """H_Stark = -E * z in atomic units."""

    z_op = build_z_matrix(basis, sparse_out=sparse_out)
    return (-e_field) * z_op


def build_toy_pt_matrix(
    basis: NonRelBasis,
    g_pt: float,
    sigma: float,
    profile: PTProfile = "gaussian",
    *,
    sparse_out: bool = False,
):
    """Toy CP/T-odd matrix H_PT = g_PT * rho_sigma(r) * z.

    The Gaussian profile acts as a finite-size regulator near the origin.
    """

    dim = len(basis)
    mat = sparse.lil_matrix((dim, dim), dtype=float) if sparse_out else np.zeros((dim, dim), dtype=float)

    for i, si in enumerate(basis.states):
        for j in range(i, dim):
            sj = basis.states[j]
            val = g_pt * toy_pt_matrix_element(si, sj, sigma=sigma, z_nuc=basis.z_nuc, profile=profile)
            if val == 0.0:
                continue
            mat[i, j] = val
            mat[j, i] = val

    return mat.tocsr() if sparse_out else mat
