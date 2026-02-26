"""Dirac-basis scaffolding |n kappa m_j| for pilot relativistic workflows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class DiracState:
    n: int
    kappa: int
    m_j: float


@dataclass(frozen=True)
class DiracBasis:
    states: tuple[DiracState, ...]
    z_nuc: float
    index: dict[DiracState, int]

    def __len__(self) -> int:
        return len(self.states)


def kappa_to_l_j(kappa: int) -> tuple[int, float]:
    if kappa == 0:
        raise ValueError("kappa cannot be 0")
    if kappa < 0:
        l = -kappa - 1
    else:
        l = kappa
    j = abs(kappa) - 0.5
    return l, j


def _m_values_for_j(j: float) -> list[float]:
    two_j = int(round(2.0 * j))
    return [0.5 * two_m for two_m in range(-two_j, two_j + 1, 2)]


def build_dirac_basis(
    n_max: int,
    *,
    z_nuc: float = 1.0,
    m_j_filter: list[float] | None = None,
) -> DiracBasis:
    """Generate a bound-state Dirac index set with principal cutoff n<=n_max.

    The radial solver in this repository is approximate; this basis is for pilot
    relativistic selection rules and matrix workflows.
    """

    states: list[DiracState] = []
    for n in range(1, n_max + 1):
        for kappa in [k for k in range(-n, n + 1) if k != 0]:
            if abs(kappa) > n:
                continue
            l, j = kappa_to_l_j(kappa)
            # This project uses non-rel radial proxies for Dirac components, which require l<n.
            if l >= n:
                continue
            m_values = _m_values_for_j(j)
            for m_j in m_values:
                if m_j_filter is not None and m_j not in m_j_filter:
                    continue
                states.append(DiracState(n=n, kappa=kappa, m_j=m_j))

    states_t = tuple(states)
    index = {s: i for i, s in enumerate(states_t)}
    return DiracBasis(states=states_t, z_nuc=float(z_nuc), index=index)


def basis_summary(basis: DiracBasis) -> dict:
    return {
        "z_nuc": basis.z_nuc,
        "dimension": len(basis),
        "n_min": min(s.n for s in basis.states) if basis.states else None,
        "n_max": max(s.n for s in basis.states) if basis.states else None,
        "kappa_values": sorted({s.kappa for s in basis.states}),
        "m_j_values": sorted({s.m_j for s in basis.states}),
    }
