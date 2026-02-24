"""Physical constants and atomic-unit helpers."""

from dataclasses import dataclass

# CODATA-like constants for reporting only; the numerical pipeline uses atomic units.
HARTREE_TO_EV = 27.211386245988
BOHR_RADIUS_M = 5.29177210903e-11
RYDBERG_HARTREE = 0.5


@dataclass(frozen=True)
class AtomicUnits:
    """Atomic units (used internally in all computations)."""

    hbar: float = 1.0
    m_e: float = 1.0
    e: float = 1.0
    a0: float = 1.0


AU = AtomicUnits()
