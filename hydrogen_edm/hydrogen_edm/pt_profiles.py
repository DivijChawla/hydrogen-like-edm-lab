"""Utilities for toy PT profile definitions and size matching."""

from __future__ import annotations

from math import sqrt
from typing import Literal

PTProfile = Literal["gaussian", "yukawa"]


def rms_radius_factor(profile: PTProfile) -> float:
    """Return factor f such that sqrt(<r^2>) = f * sigma."""

    if profile == "gaussian":
        # rho ~ exp(-(r/sigma)^2)
        return sqrt(1.5)
    if profile == "yukawa":
        # rho ~ exp(-r/sigma)
        return sqrt(12.0)
    raise ValueError(f"Unknown PT profile: {profile}")


def convert_sigma_between_profiles(sigma: float, from_profile: PTProfile, to_profile: PTProfile) -> float:
    """Map sigma values by matching RMS radius across profile families."""

    if from_profile == to_profile:
        return float(sigma)
    return float(sigma) * rms_radius_factor(from_profile) / rms_radius_factor(to_profile)
