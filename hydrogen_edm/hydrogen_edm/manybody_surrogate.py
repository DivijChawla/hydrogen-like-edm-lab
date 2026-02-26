"""Many-body surrogate correction layers for one-electron shell contributions.

This is a controlled surrogate model, not a full DHF/MBPT/CI implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

from .constants import FINE_STRUCTURE_ALPHA
from .many_electron import OrbitalOccupation


@dataclass(frozen=True)
class SurrogateCorrelationModel:
    """Dimensionless coefficients for surrogate correlation layers."""

    rpa_strength: float = 2.4
    sigma_strength: float = 1.2
    s_wave_boost: float = 0.25
    p_wave_boost: float = 0.10


@dataclass(frozen=True)
class ShellLayerResult:
    label: str
    d_dhf: float
    d_rpa: float
    d_sigma: float
    f_rpa: float
    f_sigma: float


@dataclass(frozen=True)
class LayeredTotal:
    d_dhf: float
    d_rpa: float
    d_sigma: float
    shell_results: tuple[ShellLayerResult, ...]


def _orbital_boost(orb: OrbitalOccupation, model: SurrogateCorrelationModel) -> float:
    if orb.l == 0:
        return 1.0 + model.s_wave_boost
    if orb.l == 1:
        return 1.0 + model.p_wave_boost
    return 1.0


def surrogate_factors(
    *,
    z_nuc: float,
    orbital: OrbitalOccupation,
    model: SurrogateCorrelationModel = SurrogateCorrelationModel(),
) -> tuple[float, float]:
    """Return (f_rpa, f_sigma) multiplicative factors for one shell."""

    za = float(z_nuc) * FINE_STRUCTURE_ALPHA
    n_eff = float(orbital.n + orbital.l + 1)
    boost = _orbital_boost(orbital, model)

    # RPA-like core polarization correction (dominant, O((Z alpha)^2)).
    f_rpa = 1.0 + model.rpa_strength * (za**2) * boost * (1.0 + 0.2 / n_eff)
    # Sigma-like Brueckner correction (subleading, O((Z alpha)^3)).
    f_sigma = 1.0 + model.sigma_strength * (za**3) * boost / (orbital.n + 0.5)
    return float(f_rpa), float(f_sigma)


def apply_surrogate_layers(
    *,
    shell_contributions_dhf: dict[str, float],
    config: tuple[OrbitalOccupation, ...],
    z_nuc: float,
    model: SurrogateCorrelationModel = SurrogateCorrelationModel(),
) -> LayeredTotal:
    """Apply surrogate correlation layers on shell-resolved DHF-like contributions."""

    shell_rows: list[ShellLayerResult] = []
    d_dhf = 0.0
    d_rpa = 0.0
    d_sigma = 0.0

    for orb in config:
        d0 = float(shell_contributions_dhf.get(orb.label, 0.0))
        f_rpa, f_sigma = surrogate_factors(z_nuc=z_nuc, orbital=orb, model=model)
        d1 = d0 * f_rpa
        d2 = d1 * f_sigma
        shell_rows.append(
            ShellLayerResult(
                label=orb.label,
                d_dhf=d0,
                d_rpa=d1,
                d_sigma=d2,
                f_rpa=f_rpa,
                f_sigma=f_sigma,
            )
        )
        d_dhf += d0
        d_rpa += d1
        d_sigma += d2

    return LayeredTotal(
        d_dhf=float(d_dhf),
        d_rpa=float(d_rpa),
        d_sigma=float(d_sigma),
        shell_results=tuple(shell_rows),
    )
