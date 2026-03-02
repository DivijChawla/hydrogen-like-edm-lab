"""One-electron Dirac-SPS workflow with finite-size nucleus models."""

from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.integrate import solve_ivp

from .angular import cos_theta_matrix_element
from .basis_dirac import DiracBasis, DiracState, build_dirac_basis, kappa_to_l_j
from .constants import FINE_STRUCTURE_ALPHA, LIGHT_SPEED_AU
from .radial import gaussian_nuclear_profile, yukawa_nuclear_profile
from .solver import adiabatic_index, diagonalize, induced_dipole_from_mixing

_RADIAL_PTS_OUT = 1800
_RADIAL_PTS_IN = 2200
_INTEGRAL_PTS = 2600
_TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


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


def _dirac_r_min(z_nuc: float) -> float:
    return float(min(1e-6, 1e-4 / max(z_nuc, 1.0)))


def _dirac_r_max(n: int, z_nuc: float) -> float:
    z_eff = max(z_nuc, 1.0)
    return float(max(120.0 * (n**2) / z_eff, 40.0 / z_eff))


def _dirac_match_radius(n: int, z_nuc: float, r_max: float) -> float:
    z_eff = max(z_nuc, 1.0)
    core = max((n**2) / z_eff, 0.05 / z_eff)
    return float(min(core, 0.4 * r_max))


def _radial_upper(n_a: int, n_b: int, z_nuc: float, sigma: float) -> float:
    bohr_tail = 60.0 * (max(n_a, n_b) ** 2) / z_nuc
    return float(max(bohr_tail, 20.0 * sigma))


def _rho(profile: str, r: np.ndarray, sigma: float) -> np.ndarray:
    if profile == "gaussian":
        return np.asarray(gaussian_nuclear_profile(r, sigma), dtype=float)
    if profile == "yukawa":
        return np.asarray(yukawa_nuclear_profile(r, sigma), dtype=float)
    raise ValueError(f"unknown nuclear profile: {profile}")


def _radial_rhs(r: float, y: np.ndarray, *, kappa: int, e_bind: float, z_nuc: float) -> list[float]:
    p, q = y
    c = LIGHT_SPEED_AU
    c2 = c * c
    v = -z_nuc / r
    dp = -(kappa / r) * p + ((e_bind + 2.0 * c2 - v) / c) * q
    dq = (kappa / r) * q - ((e_bind - v) / c) * p
    return [dp, dq]


@lru_cache(maxsize=10000)
def _solve_dirac_state(n: int, kappa: int, z_nuc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized radial spinor components (P,Q) on a stitched log grid."""

    e_bind = dirac_binding_energy_au(n, kappa, z_nuc)
    za = z_nuc * FINE_STRUCTURE_ALPHA
    gamma = sqrt(kappa**2 - za**2)
    r0 = _dirac_r_min(z_nuc)
    r_max = _dirac_r_max(n, z_nuc)
    r_match = _dirac_match_radius(n, z_nuc, r_max)

    r_out = np.geomspace(r0, r_match, _RADIAL_PTS_OUT)
    p0 = r0**gamma
    q0 = ((gamma + kappa) / za) * p0 if za > 0.0 else 0.0
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        out = solve_ivp(
            lambda rr, yy: _radial_rhs(rr, yy, kappa=kappa, e_bind=e_bind, z_nuc=z_nuc),
            (r0, r_match),
            [p0, q0],
            t_eval=r_out,
            rtol=1e-9,
            atol=1e-12,
            method="DOP853",
        )
    if not out.success:
        raise RuntimeError(f"Dirac outward integration failed for (n,kappa)=({n},{kappa}): {out.message}")

    c = LIGHT_SPEED_AU
    lam_sq = max(1e-20, -e_bind * (e_bind + 2.0 * c * c) / (c * c))
    lam = sqrt(lam_sq)
    p_rmax = np.exp(-lam * r_max)
    q_rmax = (e_bind / (c * lam)) * p_rmax
    r_in = np.geomspace(r_match, r_max, _RADIAL_PTS_IN)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        inn = solve_ivp(
            lambda rr, yy: _radial_rhs(rr, yy, kappa=kappa, e_bind=e_bind, z_nuc=z_nuc),
            (r_max, r_match),
            [p_rmax, q_rmax],
            t_eval=r_in[::-1],
            rtol=1e-9,
            atol=1e-12,
            method="DOP853",
        )
    if not inn.success:
        raise RuntimeError(f"Dirac inward integration failed for (n,kappa)=({n},{kappa}): {inn.message}")

    y_out_m = out.y[:, -1]
    y_in_m = inn.y[:, -1]
    scale = float(np.dot(y_out_m, y_in_m) / max(np.dot(y_in_m, y_in_m), 1e-300))

    p_out = out.y[0]
    q_out = out.y[1]
    p_in = (scale * inn.y[0])[::-1]
    q_in = (scale * inn.y[1])[::-1]

    r_grid = np.concatenate([r_out, r_in[1:]])
    p_grid = np.concatenate([p_out, p_in[1:]])
    q_grid = np.concatenate([q_out, q_in[1:]])

    norm = _TRAPEZOID(p_grid * p_grid + q_grid * q_grid, r_grid)
    if not np.isfinite(norm) or norm <= 0.0:
        raise RuntimeError(f"non-positive Dirac norm for (n,kappa)=({n},{kappa})")

    norm_sqrt = sqrt(float(norm))
    return r_grid, p_grid / norm_sqrt, q_grid / norm_sqrt


def _components_at_r(n: int, kappa: int, z_nuc: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_grid, p_grid, q_grid = _solve_dirac_state(n, kappa, z_nuc)
    p = np.interp(r, r_grid, p_grid, left=0.0, right=0.0)
    q = np.interp(r, r_grid, q_grid, left=0.0, right=0.0)
    return p, q


def _integration_grid(n_a: int, n_b: int, z_nuc: float, sigma: float | None) -> np.ndarray:
    if sigma is None:
        upper = 60.0 * (max(n_a, n_b) ** 2) / z_nuc
    else:
        upper = _radial_upper(n_a, n_b, z_nuc, sigma)
    r0 = _dirac_r_min(z_nuc)
    return np.geomspace(r0, upper, _INTEGRAL_PTS)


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
    r = _integration_grid(n_a, n_b, z_nuc, sigma)
    p_a, q_a = _components_at_r(n_a, kappa_a, z_nuc, r)
    p_b, q_b = _components_at_r(n_b, kappa_b, z_nuc, r)
    q_a = small_component_scale * q_a
    q_b = small_component_scale * q_b
    integrand = _rho(profile, r, sigma) * (p_a * q_b - q_a * p_b)
    return float(_TRAPEZOID(integrand, r))


def _spinor_coeffs(kappa: int, m_j: float) -> tuple[tuple[int, float], tuple[int, float]]:
    """Return [(m_l for m_s=+1/2, coeff), (m_l for m_s=-1/2, coeff)]."""

    l, _ = kappa_to_l_j(kappa)
    den = 2.0 * l + 1.0

    if kappa < 0:
        c_plus = sqrt(max(l + m_j + 0.5, 0.0) / den)
        c_minus = sqrt(max(l - m_j + 0.5, 0.0) / den)
    else:
        c_plus = sqrt(max(l - m_j + 0.5, 0.0) / den)
        c_minus = -sqrt(max(l + m_j + 0.5, 0.0) / den)

    m_l_plus = int(round(m_j - 0.5))
    m_l_minus = int(round(m_j + 0.5))
    return (m_l_plus, c_plus), (m_l_minus, c_minus)


def _dirac_z_angular_factor(kappa_a: int, kappa_b: int, m_j: float) -> float:
    l_a, _ = kappa_to_l_j(kappa_a)
    l_b, _ = kappa_to_l_j(kappa_b)

    (m_la_p, c_a_p), (m_la_m, c_a_m) = _spinor_coeffs(kappa_a, m_j)
    (m_lb_p, c_b_p), (m_lb_m, c_b_m) = _spinor_coeffs(kappa_b, m_j)

    val = 0.0
    if m_la_p == m_lb_p:
        val += c_a_p * c_b_p * cos_theta_matrix_element(l_a, m_la_p, l_b, m_lb_p)
    if m_la_m == m_lb_m:
        val += c_a_m * c_b_m * cos_theta_matrix_element(l_a, m_la_m, l_b, m_lb_m)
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
    r = _integration_grid(n_a, n_b, z_nuc, sigma=None)
    p_a, q_a = _components_at_r(n_a, kappa_a, z_nuc, r)
    p_b, q_b = _components_at_r(n_b, kappa_b, z_nuc, r)
    q_a = small_component_scale * q_a
    q_b = small_component_scale * q_b
    integrand = r * (p_a * p_b + q_a * q_b)
    return float(_TRAPEZOID(integrand, r))


def dirac_sps_selection_rule(a: DiracState, b: DiracState) -> bool:
    return (a.m_j == b.m_j) and (abs(a.kappa) == abs(b.kappa)) and (a.kappa != b.kappa)


def dirac_e1_selection_rule(a: DiracState, b: DiracState) -> bool:
    if a.m_j != b.m_j:
        return False
    return abs(_dirac_z_angular_factor(a.kappa, b.kappa, a.m_j)) > 1e-14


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
            ang = _dirac_z_angular_factor(a.kappa, b.kappa, a.m_j)
            if ang == 0.0:
                continue
            rad = _radial_e1_integral(a.n, a.kappa, b.n, b.kappa, basis.z_nuc, small_component_scale)
            val = ang * rad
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
    _, evecs = diagonalize(h)
    ref = target_index if target_index is not None else ground_index_from_h0(build_dirac_h0(basis))
    eig_idx = adiabatic_index(evecs, ref)
    vec = evecs[:, eig_idx]
    z_op = build_dirac_z_matrix(basis, small_component_scale=small_component_scale)
    return float(-np.real(np.einsum("i,ij,j->", np.conjugate(vec), z_op, vec)))


def build_dirac_pilot_basis(n_max: int, z_nuc: int) -> DiracBasis:
    return build_dirac_basis(n_max=n_max, z_nuc=z_nuc, m_j_filter=[-0.5, 0.5])
