"""CPV operator helpers with finite-size nuclear model controls.

This module provides a reproducible operator layer for joint C_S and d_e fits.
It is intentionally lightweight and meant for controlled pipeline studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import pi, sqrt

import numpy as np

from .constants import FINE_STRUCTURE_ALPHA
from .radial import gaussian_nuclear_profile

_TRAPEZOID = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


@dataclass(frozen=True)
class NuclearModel:
    profile: str = "fermi"
    sigma: float = 0.12
    c_fermi: float = 0.10
    a_fermi: float = 0.02


@dataclass(frozen=True)
class OperatorResponse:
    k_cs_scale: float
    k_de_scale: float
    nuclear_rms_radius: float


def gaussian_density(r: np.ndarray | float, sigma: float) -> np.ndarray:
    return np.asarray(gaussian_nuclear_profile(r, sigma), dtype=float)


@lru_cache(maxsize=512)
def _fermi_norm_const(c_fermi: float, a_fermi: float) -> float:
    r_max = max(4.0, 25.0 * max(c_fermi, a_fermi))
    r = np.geomspace(1e-7, r_max, 6000)
    shape = 1.0 / (1.0 + np.exp((r - c_fermi) / a_fermi))
    integ = 4.0 * pi * _TRAPEZOID((r * r) * shape, r)
    if integ <= 0.0 or not np.isfinite(integ):
        raise ValueError("invalid Fermi density normalization integral")
    return float(1.0 / integ)


def fermi_density(r: np.ndarray | float, c_fermi: float, a_fermi: float) -> np.ndarray:
    r_arr = np.asarray(r, dtype=float)
    rho0 = _fermi_norm_const(float(c_fermi), float(a_fermi))
    return rho0 / (1.0 + np.exp((r_arr - c_fermi) / a_fermi))


@lru_cache(maxsize=1024)
def nuclear_rms_radius(profile: str, sigma: float, c_fermi: float, a_fermi: float) -> float:
    r_max = max(4.0, 25.0 * max(sigma, c_fermi, a_fermi))
    r = np.geomspace(1e-7, r_max, 8000)
    if profile == "gaussian":
        rho = gaussian_density(r, sigma)
    elif profile == "fermi":
        rho = fermi_density(r, c_fermi, a_fermi)
    else:
        raise ValueError(f"unknown nuclear profile: {profile}")

    norm = 4.0 * pi * _TRAPEZOID((r * r) * rho, r)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("invalid nuclear density normalization")
    r2 = 4.0 * pi * _TRAPEZOID((r**4) * rho, r) / norm
    if r2 <= 0.0:
        raise ValueError("invalid nuclear radius moment")
    return float(sqrt(r2))


def finite_size_factor(
    *,
    z_nuc: float,
    model: NuclearModel,
    reference_sigma: float = 0.12,
) -> float:
    """Finite-size operator scaling relative to a Gaussian reference size."""

    ref_rms = nuclear_rms_radius("gaussian", reference_sigma, model.c_fermi, model.a_fermi)
    rms = nuclear_rms_radius(model.profile, model.sigma, model.c_fermi, model.a_fermi)
    za = float(z_nuc) * FINE_STRUCTURE_ALPHA
    # Keep scale smooth and monotone in effective short-range size.
    size_ratio = rms / ref_rms
    return float(size_ratio * (1.0 + 0.35 * za * za))


def operator_response_scales(z_nuc: float, model: NuclearModel) -> OperatorResponse:
    """Return multiplicative response scales for C_S and d_e operators."""

    za = float(z_nuc) * FINE_STRUCTURE_ALPHA
    fs = finite_size_factor(z_nuc=z_nuc, model=model)
    # d_e channel receives additional relativistic enhancement compared to C_S.
    k_cs = fs
    k_de = fs * (1.0 + 1.8 * za * za)
    rms = nuclear_rms_radius(model.profile, model.sigma, model.c_fermi, model.a_fermi)
    return OperatorResponse(k_cs_scale=float(k_cs), k_de_scale=float(k_de), nuclear_rms_radius=float(rms))


def apply_sign_convention(value: float, convention: str = "atomic") -> float:
    """Apply explicit sign convention mapping.

    - atomic: default convention used in this repository.
    - legacy: opposite sign convention retained for cross-check tests.
    """

    if convention == "atomic":
        return float(value)
    if convention == "legacy":
        return float(-value)
    raise ValueError(f"unknown sign convention: {convention}")


def convention_pair(value: float) -> tuple[float, float]:
    return (apply_sign_convention(value, "atomic"), apply_sign_convention(value, "legacy"))
