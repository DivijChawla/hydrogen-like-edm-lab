"""Hydrogenic radial wavefunctions and cached radial integrals."""

from __future__ import annotations

from functools import lru_cache
from math import factorial, pi, sqrt
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import eval_genlaguerre

_EPSABS = 1e-11
_EPSREL = 1e-9
_LIMIT = 300
_LIMIT_FALLBACK = 400
_UPPER_BOHR_MULT = 60.0
_UPPER_SIGMA_MULT = 20.0


def get_radial_integration_options() -> dict[str, float | int]:
    return {
        "epsabs": float(_EPSABS),
        "epsrel": float(_EPSREL),
        "limit": int(_LIMIT),
        "limit_fallback": int(_LIMIT_FALLBACK),
        "upper_bohr_mult": float(_UPPER_BOHR_MULT),
        "upper_sigma_mult": float(_UPPER_SIGMA_MULT),
    }


def set_radial_integration_options(
    *,
    epsabs: float | None = None,
    epsrel: float | None = None,
    limit: int | None = None,
    limit_fallback: int | None = None,
    upper_bohr_mult: float | None = None,
    upper_sigma_mult: float | None = None,
    clear_cache: bool = True,
) -> None:
    global _EPSABS, _EPSREL, _LIMIT, _LIMIT_FALLBACK, _UPPER_BOHR_MULT, _UPPER_SIGMA_MULT
    if epsabs is not None:
        _EPSABS = float(epsabs)
    if epsrel is not None:
        _EPSREL = float(epsrel)
    if limit is not None:
        _LIMIT = int(limit)
    if limit_fallback is not None:
        _LIMIT_FALLBACK = int(limit_fallback)
    if upper_bohr_mult is not None:
        _UPPER_BOHR_MULT = float(upper_bohr_mult)
    if upper_sigma_mult is not None:
        _UPPER_SIGMA_MULT = float(upper_sigma_mult)

    if clear_cache:
        radial_moment.cache_clear()
        radial_moment_gaussian_profile.cache_clear()
        radial_moment_yukawa_profile.cache_clear()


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


def yukawa_nuclear_profile(r: np.ndarray | float, sigma: float) -> np.ndarray:
    """Normalized 3D Yukawa-like exponential profile rho(r) ~ exp(-r/sigma)."""

    r_arr = np.asarray(r, dtype=float)
    return np.exp(-r_arr / sigma) / (8.0 * pi * sigma**3)


def _radial_cutoff(n: int, n_p: int, z_nuc: float, sigma: float | None = None) -> float:
    n_scale = float(max(n, n_p))
    bohr_tail = _UPPER_BOHR_MULT * (n_scale**2) / z_nuc
    if sigma is None:
        return bohr_tail
    return max(bohr_tail, _UPPER_SIGMA_MULT * sigma)


def _quad_with_warning_fallback(func, a: float, b: float, *, split: float | None = None) -> float:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", IntegrationWarning)
        value, _ = quad(func, a, b, epsabs=_EPSABS, epsrel=_EPSREL, limit=_LIMIT)
    if not caught:
        return float(value)

    if split is None or not (a < split < b):
        return float(value)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        v1, _ = quad(func, a, split, epsabs=_EPSABS, epsrel=_EPSREL, limit=_LIMIT_FALLBACK)
        v2, _ = quad(func, split, b, epsabs=_EPSABS, epsrel=_EPSREL, limit=_LIMIT_FALLBACK)
    return float(v1 + v2)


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

    value, _ = quad(integrand, 0.0, upper, epsabs=_EPSABS, epsrel=_EPSREL, limit=_LIMIT)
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

    value, _ = quad(integrand, 0.0, upper, epsabs=_EPSABS, epsrel=_EPSREL, limit=_LIMIT)
    return float(value)


@lru_cache(maxsize=200000)
def radial_moment_yukawa_profile(
    n: int,
    l: int,
    n_p: int,
    l_p: int,
    power: int,
    sigma: float,
    z_nuc: float = 1.0,
) -> float:
    r"""\int_0^\infty dr r^power rho_sigma^Y(r) R_{nl}(r) R_{n'l'}(r)."""

    upper = _radial_cutoff(n, n_p, z_nuc, sigma)

    def integrand(r: float) -> float:
        rho = float(yukawa_nuclear_profile(r, sigma))
        return (
            (r**power)
            * rho
            * float(radial_wavefunction(n, l, r, z_nuc))
            * float(radial_wavefunction(n_p, l_p, r, z_nuc))
        )

    return _quad_with_warning_fallback(integrand, 0.0, upper, split=8.0 * sigma)
