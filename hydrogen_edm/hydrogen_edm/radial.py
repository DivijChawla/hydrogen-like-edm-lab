"""Hydrogenic radial wavefunctions and cached radial integrals."""

from __future__ import annotations

from functools import lru_cache
from math import factorial, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import eval_genlaguerre


def radial_wavefunction(n: int, l: int, r: np.ndarray | float, z_nuc: float = 1.0) -> np.ndarray:
    """Analytic non-relativistic hydrogenic radial function R_{nl}(r) in atomic units."""

    if n < 1:
        raise ValueError("n must be >= 1")
    if l < 0 or l >= n:
        raise ValueError("l must satisfy 0 <= l < n")

    r_arr = np.asarray(r, dtype=float)
    rho = 2.0 * z_nuc * r_arr / n
    prefactor = (2.0 * z_nuc / n) ** 1.5
    prefactor *= sqrt(factorial(n - l - 1) / (2.0 * n * factorial(n + l)))
    lag = eval_genlaguerre(n - l - 1, 2 * l + 1, rho)
    return prefactor * np.exp(-rho / 2.0) * rho**l * lag


def gaussian_nuclear_profile(r: np.ndarray | float, sigma: float) -> np.ndarray:
    """Normalized 3D Gaussian profile rho(r)."""

    r_arr = np.asarray(r, dtype=float)
    return np.exp(-(r_arr / sigma) ** 2) / (pi ** 1.5 * sigma**3)


def _radial_cutoff(n: int, n_p: int, z_nuc: float, sigma: float | None = None) -> float:
    n_scale = float(max(n, n_p))
    bohr_tail = 60.0 * (n_scale**2) / z_nuc
    if sigma is None:
        return bohr_tail
    return max(bohr_tail, 20.0 * sigma)


@lru_cache(maxsize=200000)
def radial_moment(
    n: int,
    l: int,
    n_p: int,
    l_p: int,
    power: int,
    z_nuc: float = 1.0,
) -> float:
    r"""\int_0^\infty dr r^power R_{nl}(r) R_{n'l'}(r)."""

    upper = _radial_cutoff(n, n_p, z_nuc)

    def integrand(r: float) -> float:
        return (r**power) * float(radial_wavefunction(n, l, r, z_nuc)) * float(
            radial_wavefunction(n_p, l_p, r, z_nuc)
        )

    value, _ = quad(integrand, 0.0, upper, epsabs=1e-11, epsrel=1e-9, limit=300)
    return float(value)


@lru_cache(maxsize=200000)
def radial_moment_gaussian_profile(
    n: int,
    l: int,
    n_p: int,
    l_p: int,
    power: int,
    sigma: float,
    z_nuc: float = 1.0,
) -> float:
    r"""\int_0^\infty dr r^power rho_sigma(r) R_{nl}(r) R_{n'l'}(r)."""

    upper = _radial_cutoff(n, n_p, z_nuc, sigma)

    def integrand(r: float) -> float:
        rho = float(gaussian_nuclear_profile(r, sigma))
        return (
            (r**power)
            * rho
            * float(radial_wavefunction(n, l, r, z_nuc))
            * float(radial_wavefunction(n_p, l_p, r, z_nuc))
        )

    value, _ = quad(integrand, 0.0, upper, epsabs=1e-11, epsrel=1e-9, limit=300)
    return float(value)
