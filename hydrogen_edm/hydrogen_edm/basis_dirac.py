"""Optional minimal Dirac-basis scaffolding |n kappa m_j|.

This module is intentionally lightweight; the main pipeline in this project is non-relativistic.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class DiracState:
    n: int
    kappa: int
    m_j: float


def build_dirac_basis(n_max: int) -> tuple[DiracState, ...]:
    """Generate a simple bound-state index set.

    The full Dirac radial problem is not solved in this mini-pipeline.
    """

    states: list[DiracState] = []
    for n in range(1, n_max + 1):
        # kappa in [-n, ..., -1, 1, ..., n-1]
        for kappa in [k for k in range(-(n - 1), n) if k != 0]:
            j = abs(kappa) - 0.5
            m_values = [m for m in _frange(-j, j, 1.0)]
            for m_j in m_values:
                states.append(DiracState(n=n, kappa=kappa, m_j=m_j))
    return tuple(states)


def _frange(start: float, stop: float, step: float):
    x = start
    while x <= stop + 1e-9:
        yield round(x, 6)
        x += step
