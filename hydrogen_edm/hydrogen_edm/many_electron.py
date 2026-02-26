"""Independent-particle many-electron proxy built on single-electron hydrogenic states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis_nonrel import NLmState, NonRelBasis
from .hamiltonian import build_h0, build_hamiltonian
from .operators import build_toy_pt_matrix, build_z_matrix
from .solver import adiabatic_index, diagonalize, induced_dipole_from_mixing


@dataclass(frozen=True)
class OrbitalOccupation:
    n: int
    l: int
    occupancy: float
    label: str


def build_configuration(name: str) -> tuple[OrbitalOccupation, ...]:
    presets = {
        "hydrogen_1s": (OrbitalOccupation(1, 0, 1.0, "1s"),),
        "helium_like_1s2": (OrbitalOccupation(1, 0, 2.0, "1s"),),
        "lithium_like": (OrbitalOccupation(1, 0, 2.0, "1s"), OrbitalOccupation(2, 0, 1.0, "2s")),
        "sodium_like": (
            OrbitalOccupation(1, 0, 2.0, "1s"),
            OrbitalOccupation(2, 0, 2.0, "2s"),
            OrbitalOccupation(2, 1, 6.0, "2p"),
            OrbitalOccupation(3, 0, 1.0, "3s"),
        ),
        "neon_like": (
            OrbitalOccupation(1, 0, 2.0, "1s"),
            OrbitalOccupation(2, 0, 2.0, "2s"),
            OrbitalOccupation(2, 1, 6.0, "2p"),
        ),
    }
    if name not in presets:
        raise ValueError(f"unknown configuration preset: {name}")
    return presets[name]


def _m_values(l: int) -> list[int]:
    return list(range(-l, l + 1))


def _orbital_weights(orb: OrbitalOccupation) -> dict[int, float]:
    deg = 2 * (2 * orb.l + 1)
    if orb.occupancy > deg + 1e-12:
        raise ValueError(f"occupancy {orb.occupancy} exceeds shell degeneracy {deg} for l={orb.l}")
    # Spin is not explicit in this single-electron basis, so occupancy per m absorbs spin factor.
    w = orb.occupancy / (2 * orb.l + 1)
    return {m: w for m in _m_values(orb.l)}


def many_electron_edm_perturbative(
    basis: NonRelBasis,
    *,
    config: tuple[OrbitalOccupation, ...],
    g_pt: float,
    sigma: float,
    pt_profile: str = "gaussian",
) -> tuple[float, dict[str, float]]:
    z_op = build_z_matrix(basis)
    hpt = build_toy_pt_matrix(basis, g_pt=g_pt, sigma=sigma, profile=pt_profile)
    e = np.diag(build_h0(basis))

    total = 0.0
    contrib: dict[str, float] = {}
    for orb in config:
        subtotal = 0.0
        for m, weight in _orbital_weights(orb).items():
            st = NLmState(n=orb.n, l=orb.l, m=m)
            if st not in basis.index:
                continue
            idx = basis.index[st]
            d = induced_dipole_from_mixing(e, z_op, hpt, idx)
            subtotal += weight * d
        contrib[orb.label] = float(subtotal)
        total += subtotal
    return float(total), contrib


def many_electron_edm_diagonalized(
    basis: NonRelBasis,
    *,
    config: tuple[OrbitalOccupation, ...],
    g_pt: float,
    sigma: float,
    pt_profile: str = "gaussian",
    e_field: float = 0.0,
) -> tuple[float, dict[str, float]]:
    z_op = build_z_matrix(basis)
    h = build_hamiltonian(basis, g_pt=g_pt, sigma=sigma, pt_profile=pt_profile, e_field=e_field)
    _, evecs = diagonalize(h)

    total = 0.0
    contrib: dict[str, float] = {}
    for orb in config:
        subtotal = 0.0
        for m, weight in _orbital_weights(orb).items():
            st = NLmState(n=orb.n, l=orb.l, m=m)
            if st not in basis.index:
                continue
            ref = basis.index[st]
            eig_idx = adiabatic_index(evecs, ref)
            vec = evecs[:, eig_idx]
            d = float(-np.real(np.einsum("i,ij,j->", np.conjugate(vec), z_op, vec)))
            subtotal += weight * d
        contrib[orb.label] = float(subtotal)
        total += subtotal
    return float(total), contrib
