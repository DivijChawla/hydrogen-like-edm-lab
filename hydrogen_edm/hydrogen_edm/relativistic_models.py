"""Relativistic model hierarchy helpers for hydrogen-like benchmarking."""

from __future__ import annotations

from .constants import FINE_STRUCTURE_ALPHA
from .dirac_sps import dirac_binding_energy_au
from .hamiltonian import hydrogen_energy_au


def nonrel_energy_au(n: int, z_nuc: float) -> float:
    """Schrodinger-Coulomb binding energy in Hartree."""

    return float(hydrogen_energy_au(n, z_nuc))


def pauli_fine_structure_energy_au(n: int, j: float, z_nuc: float) -> float:
    r"""Leading-order fine-structure corrected energy in Hartree.

    Uses
        E = E_nr - Z^4 alpha^2/(2 n^3) * (1/(j+1/2) - 3/(4n))
    which is O((Z alpha)^2) in Hartree units.
    """

    e_nr = nonrel_energy_au(n, z_nuc)
    corr = -((z_nuc**4) * (FINE_STRUCTURE_ALPHA**2)) / (2.0 * (n**3))
    corr *= (1.0 / (j + 0.5) - 3.0 / (4.0 * n))
    return float(e_nr + corr)


def dirac_energy_au(n: int, kappa: int, z_nuc: float) -> float:
    """Exact point-Coulomb Dirac one-electron binding energy in Hartree."""

    return float(dirac_binding_energy_au(n, kappa, z_nuc))


def pauli_2p_fine_splitting_au(z_nuc: float) -> float:
    r"""Leading-order 2p fine splitting E(2p3/2)-E(2p1/2) in Hartree."""

    return float((z_nuc**4) * (FINE_STRUCTURE_ALPHA**2) / 32.0)
