"""Pilot Dirac-SPS workflow (semi-relativistic proxy, finite-size nucleus)."""

from __future__ import annotations

from functools import lru_cache
from math import sqrt
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad

from .basis_dirac import DiracBasis, DiracState, build_dirac_basis, kappa_to_l_j
from .constants import FINE_STRUCTURE_ALPHA, LIGHT_SPEED_AU
from .radial import gaussian_nuclear_profile, radial_wavefunction, yukawa_nuclear_profile
from .solver import adiabatic_index, diagonalize, induced_dipole_from_mixing


def dirac_binding_energy_au(n: int, kappa: int, z_nuc: float) -> float:
    """Point-Coulomb Dirac binding energy E - m c^2 in Hartree."""

    za = z_nuc * FINE_STRUCTURE_ALPHA
    gamma = sqrt(kappa**2 - za**2)
    n_r = n - abs(kappa)
    if n_r < 0:
        raise ValueError(f"invalid (n,kappa)=({n},{kappa})")
    denom = n_r + gamma
    e_tot = LIGHT_SPEED_AU**2 / sqrt(1.0 + (za / denom) ** 2)
    return float(e_tot - LIGHT_SPEED_AU**2)


def _eta_small_component(n: int, kappa: int, z_nuc: float) -> float:
    # Pauli-like scaling for small component; sign(kappa) keeps opposite-parity channels distinct.
    scale = (z_nuc * FINE_STRUCTURE_ALPHA) / max(n + abs(kappa), 1)
    return float(np.sign(kappa) * scale)


def _radial_upper(n_a: int, n_b: int, z_nuc: float, sigma: float) -> float:
    bohr_tail = 60.0 * (max(n_a, n_b) ** 2) / z_nuc
    return max(bohr_tail, 20.0 * sigma)


def _rho(profile: str, r: float, sigma: float) -> float:
    if profile == "gaussian":
        return float(gaussian_nuclear_profile(r, sigma))
    if profile == "yukawa":
        return float(yukawa_nuclear_profile(r, sigma))
    raise ValueError(f"unknown nuclear profile: {profile}")


@lru_cache(maxsize=400000)
def _radial_sps_integral(
    n_a: int,
    kappa_a: int,
    n_b: int,
    kappa_b: int,
    sigma: float,
    z_nuc: float,
    profile: str,
    small_component_scale: float = 1.0,
) -> float:
    l_a, _ = kappa_to_l_j(kappa_a)
    l_b, _ = kappa_to_l_j(kappa_b)
    eta_a = small_component_scale * _eta_small_component(n_a, kappa_a, z_nuc)
    eta_b = small_component_scale * _eta_small_component(n_b, kappa_b, z_nuc)
    upper = _radial_upper(n_a, n_b, z_nuc, sigma)

    def integrand(r: float) -> float:
        p_a = r * float(radial_wavefunction(n_a, l_a, r, z_nuc))
        p_b = r * float(radial_wavefunction(n_b, l_b, r, z_nuc))
        q_a = eta_a * p_a
        q_b = eta_b * p_b
        return _rho(profile, r, sigma) * (p_a * q_b - q_a * p_b)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        val, _ = quad(integrand, 0.0, upper, epsabs=1e-11, epsrel=1e-9, limit=300)
    return float(val)


@lru_cache(maxsize=400000)
def _radial_e1_integral(
    n_a: int,
    kappa_a: int,
    n_b: int,
    kappa_b: int,
    z_nuc: float,
    small_component_scale: float = 1.0,
) -> float:
    l_a, _ = kappa_to_l_j(kappa_a)
    l_b, _ = kappa_to_l_j(kappa_b)
    eta_a = small_component_scale * _eta_small_component(n_a, kappa_a, z_nuc)
    eta_b = small_component_scale * _eta_small_component(n_b, kappa_b, z_nuc)

    upper = 60.0 * (max(n_a, n_b) ** 2) / z_nuc

    def integrand(r: float) -> float:
        p_a = r * float(radial_wavefunction(n_a, l_a, r, z_nuc))
        p_b = r * float(radial_wavefunction(n_b, l_b, r, z_nuc))
        q_a = eta_a * p_a
        q_b = eta_b * p_b
        return r * (p_a * p_b + q_a * q_b)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        val, _ = quad(integrand, 0.0, upper, epsabs=1e-11, epsrel=1e-9, limit=300)
    return float(val)


def dirac_sps_selection_rule(a: DiracState, b: DiracState) -> bool:
    return (a.m_j == b.m_j) and (abs(a.kappa) == abs(b.kappa)) and (a.kappa != b.kappa)


def dirac_e1_selection_rule(a: DiracState, b: DiracState) -> bool:
    l_a, j_a = kappa_to_l_j(a.kappa)
    l_b, j_b = kappa_to_l_j(b.kappa)
    if a.m_j != b.m_j:
        return False
    if (l_a + l_b) % 2 == 0:
        return False
    if abs(j_a - j_b) > 1.0:
        return False
    return not (j_a == 0.0 and j_b == 0.0)


def build_dirac_h0(basis: DiracBasis) -> np.ndarray:
    diag = [dirac_binding_energy_au(s.n, s.kappa, basis.z_nuc) for s in basis.states]
    return np.diag(np.array(diag, dtype=float))


def build_dirac_sps_matrix(
    basis: DiracBasis,
    *,
    c_s: float,
    sigma: float,
    nuclear_profile: str = "gaussian",
    small_component_scale: float = 1.0,
) -> np.ndarray:
    dim = len(basis)
    mat = np.zeros((dim, dim), dtype=float)
    for i, a in enumerate(basis.states):
        for j in range(i, dim):
            b = basis.states[j]
            if not dirac_sps_selection_rule(a, b):
                continue
            val = c_s * _radial_sps_integral(
                a.n,
                a.kappa,
                b.n,
                b.kappa,
                sigma,
                basis.z_nuc,
                nuclear_profile,
                small_component_scale,
            )
            if val == 0.0:
                continue
            mat[i, j] = val
            mat[j, i] = val
    return mat


def build_dirac_z_matrix(basis: DiracBasis, *, small_component_scale: float = 1.0) -> np.ndarray:
    dim = len(basis)
    mat = np.zeros((dim, dim), dtype=float)
    for i, a in enumerate(basis.states):
        for j in range(i, dim):
            b = basis.states[j]
            if not dirac_e1_selection_rule(a, b):
                continue
            val = _radial_e1_integral(a.n, a.kappa, b.n, b.kappa, basis.z_nuc, small_component_scale)
            if val == 0.0:
                continue
            mat[i, j] = val
            mat[j, i] = val
    return mat


def build_dirac_hamiltonian(
    basis: DiracBasis,
    *,
    c_s: float = 0.0,
    sigma: float = 0.2,
    nuclear_profile: str = "gaussian",
    e_field: float = 0.0,
    small_component_scale: float = 1.0,
) -> np.ndarray:
    h = build_dirac_h0(basis)
    if e_field != 0.0:
        h = h - e_field * build_dirac_z_matrix(basis, small_component_scale=small_component_scale)
    if c_s != 0.0:
        h = h + build_dirac_sps_matrix(
            basis,
            c_s=c_s,
            sigma=sigma,
            nuclear_profile=nuclear_profile,
            small_component_scale=small_component_scale,
        )
    return h


def ground_index_from_h0(h0: np.ndarray) -> int:
    return int(np.argmin(np.diag(h0)))


def dirac_sps_edm_perturbative(
    basis: DiracBasis,
    *,
    c_s: float,
    sigma: float,
    nuclear_profile: str = "gaussian",
    small_component_scale: float = 1.0,
    target_index: int | None = None,
) -> float:
    h0 = build_dirac_h0(basis)
    e = np.diag(h0)
    z_op = build_dirac_z_matrix(basis, small_component_scale=small_component_scale)
    v = build_dirac_sps_matrix(
        basis,
        c_s=c_s,
        sigma=sigma,
        nuclear_profile=nuclear_profile,
        small_component_scale=small_component_scale,
    )
    idx = ground_index_from_h0(h0) if target_index is None else target_index
    return induced_dipole_from_mixing(e, z_op, v, idx)


def dirac_sps_edm_diagonalized(
    basis: DiracBasis,
    *,
    c_s: float,
    sigma: float,
    nuclear_profile: str = "gaussian",
    e_field: float = 0.0,
    small_component_scale: float = 1.0,
    target_index: int | None = None,
) -> float:
    h = build_dirac_hamiltonian(
        basis,
        c_s=c_s,
        sigma=sigma,
        nuclear_profile=nuclear_profile,
        e_field=e_field,
        small_component_scale=small_component_scale,
    )
    evals, evecs = diagonalize(h)
    ref = target_index if target_index is not None else ground_index_from_h0(build_dirac_h0(basis))
    eig_idx = adiabatic_index(evecs, ref)
    vec = evecs[:, eig_idx]
    z_op = build_dirac_z_matrix(basis, small_component_scale=small_component_scale)
    return float(-np.real(np.einsum("i,ij,j->", np.conjugate(vec), z_op, vec)))


def build_dirac_pilot_basis(n_max: int, z_nuc: int) -> DiracBasis:
    return build_dirac_basis(n_max=n_max, z_nuc=z_nuc, m_j_filter=[-0.5, 0.5])
