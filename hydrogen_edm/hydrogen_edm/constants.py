"""Physical constants and atomic-unit helpers."""

from dataclasses import dataclass

# CODATA-like constants for reporting only; the numerical pipeline uses atomic units.
HARTREE_TO_EV = 27.211386245988
BOHR_RADIUS_M = 5.29177210903e-11
RYDBERG_HARTREE = 0.5
FINE_STRUCTURE_ALPHA = 7.2973525693e-3
LIGHT_SPEED_AU = 1.0 / FINE_STRUCTURE_ALPHA


@dataclass(frozen=True)
class AtomicUnits:
    """Atomic units (used internally in all computations)."""

    hbar: float = 1.0
    m_e: float = 1.0
    e: float = 1.0
    a0: float = 1.0


AU = AtomicUnits()
