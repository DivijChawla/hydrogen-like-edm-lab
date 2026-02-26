"""Statistical inference helpers for linear-coupling EDM proxy models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearEstimate:
    g_hat: float
    variance: float
    sigma: float
    chi2: float
    ndof: int


def weighted_linear_coupling_estimate(
    sensitivities: np.ndarray,
    observations: np.ndarray,
    errors: np.ndarray,
) -> LinearEstimate:
    """Estimate coupling g in y_i = K_i * g + noise using weighted least squares."""

    k = np.asarray(sensitivities, dtype=float)
    y = np.asarray(observations, dtype=float)
    s = np.asarray(errors, dtype=float)

    if not (k.shape == y.shape == s.shape):
        raise ValueError("sensitivities, observations, and errors must have the same shape")
    if k.ndim != 1:
        raise ValueError("inputs must be 1D arrays")
    if np.any(s <= 0.0):
        raise ValueError("all errors must be positive")

    w = 1.0 / (s * s)
    fisher = float(np.sum(w * k * k))
    if fisher <= 0.0:
        raise ValueError("non-positive Fisher information")

    g_hat = float(np.sum(w * k * y) / fisher)
    variance = 1.0 / fisher
    sigma = float(np.sqrt(variance))
    resid = (y - g_hat * k) / s
    chi2 = float(np.sum(resid * resid))
    ndof = max(int(k.size - 1), 0)
    return LinearEstimate(g_hat=g_hat, variance=variance, sigma=sigma, chi2=chi2, ndof=ndof)


def interval_68(est: LinearEstimate) -> tuple[float, float]:
    return (float(est.g_hat - est.sigma), float(est.g_hat + est.sigma))
