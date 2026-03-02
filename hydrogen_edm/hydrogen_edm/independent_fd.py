"""Independent finite-difference radial solver for nonrelativistic cross-checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .angular import cos_theta_matrix_element

_TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


@dataclass(frozen=True)
class FDRadialSpectrum:
    """Finite-difference radial spectrum for a fixed orbital angular momentum l."""

    l: int
    z_nuc: float
    r: np.ndarray
    energies: np.ndarray
    u: np.ndarray


def solve_radial_spectrum(
    *,
    l: int,
    z_nuc: float = 1.0,
    r_max: float = 120.0,
    n_grid: int = 4000,
    n_states: int = 40,
) -> FDRadialSpectrum:
    """Solve radial Schrodinger equation with a Dirichlet finite-difference scheme.

    Uses u(r)=r R(r), with boundary conditions u(0)=u(r_max)=0.
    """

    if l < 0:
        raise ValueError("l must be non-negative")
    if z_nuc <= 0:
        raise ValueError("z_nuc must be positive")
    if n_grid < 200:
        raise ValueError("n_grid must be >= 200")
    if n_states < 1 or n_states > n_grid:
        raise ValueError("n_states must satisfy 1 <= n_states <= n_grid")

    h = float(r_max) / float(n_grid + 1)
    i = np.arange(1, n_grid + 1, dtype=float)
    r = i * h

    v_eff = (l * (l + 1)) / (2.0 * r * r) - z_nuc / r
    diag = 1.0 / (h * h) + v_eff
    off = np.full(n_grid - 1, -0.5 / (h * h), dtype=float)

    evals, evecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))

    # Convert Euclidean-normalized eigenvectors into continuum normalization:
    # integral |u|^2 dr ~= h * sum_i |u_i|^2 = 1.
    u = evecs / np.sqrt(h)

    return FDRadialSpectrum(
        l=l,
        z_nuc=float(z_nuc),
        r=r,
        energies=np.asarray(evals, dtype=float),
        u=np.asarray(u, dtype=float),
    )


def principal_n_for_index(*, l: int, state_index: int) -> int:
    """Map the k-th radial state for a fixed l to principal quantum number n=l+1+k."""

    if state_index < 0:
        raise ValueError("state_index must be non-negative")
    return l + 1 + state_index


def radial_dipole_element(
    spec_a: FDRadialSpectrum,
    idx_a: int,
    spec_b: FDRadialSpectrum,
    idx_b: int,
) -> float:
    """Radial integral int dr u_a(r) u_b(r) r."""

    if spec_a.r.shape != spec_b.r.shape or not np.allclose(spec_a.r, spec_b.r):
        raise ValueError("Spectra must share the same radial grid")
    return float(_TRAPEZOID(spec_a.u[:, idx_a] * spec_b.u[:, idx_b] * spec_a.r, spec_a.r))


def z_element_from_fd(
    spec_a: FDRadialSpectrum,
    idx_a: int,
    m_a: int,
    spec_b: FDRadialSpectrum,
    idx_b: int,
    m_b: int,
) -> float:
    """Compute <a|z|b> from FD radial wavefunctions and exact angular factor."""

    ang = cos_theta_matrix_element(spec_a.l, m_a, spec_b.l, m_b)
    if ang == 0.0:
        return 0.0
    return float(ang * radial_dipole_element(spec_a, idx_a, spec_b, idx_b))


def alpha_1s_from_fd(
    *,
    spec_s: FDRadialSpectrum,
    spec_p: FDRadialSpectrum,
    include_positive_energy: bool,
) -> float:
    """Compute alpha(1s) from FD spectra using p-wave intermediate states."""

    if spec_s.l != 0 or spec_p.l != 1:
        raise ValueError("alpha_1s_from_fd expects l=0 and l=1 spectra")

    e_1s = float(spec_s.energies[0])
    total = 0.0
    for j, e_j in enumerate(spec_p.energies):
        if (not include_positive_energy) and (e_j >= 0.0):
            continue
        z_1j = z_element_from_fd(spec_s, 0, 0, spec_p, j, 0)
        total += 2.0 * (z_1j**2) / (float(e_j) - e_1s)
    return float(total)
