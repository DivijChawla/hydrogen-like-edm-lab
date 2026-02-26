from hydrogen_edm.basis_dirac import build_dirac_basis
from hydrogen_edm.dirac_sps import dirac_sps_edm_perturbative
from hydrogen_edm.relativistic_models import (
    dirac_energy_au,
    nonrel_energy_au,
    pauli_2p_fine_splitting_au,
    pauli_fine_structure_energy_au,
)


def test_pauli_energy_is_better_than_nonrel_for_2p12_z20():
    z = 20.0
    e_dirac = dirac_energy_au(2, 1, z)
    e_nr = nonrel_energy_au(2, z)
    e_pauli = pauli_fine_structure_energy_au(2, 0.5, z)
    assert abs(e_pauli - e_dirac) < abs(e_nr - e_dirac)


def test_pauli_2p_splitting_matches_dirac_low_z():
    z = 20.0
    split_dirac = dirac_energy_au(2, -2, z) - dirac_energy_au(2, 1, z)
    split_pauli = pauli_2p_fine_splitting_au(z)
    rel_err = abs(split_pauli - split_dirac) / abs(split_dirac)
    assert rel_err < 0.02


def test_dirac_sps_small_component_zero_limit():
    basis = build_dirac_basis(n_max=4, z_nuc=30, m_j_filter=[-0.5, 0.5])
    d_zero = dirac_sps_edm_perturbative(
        basis,
        c_s=1e-4,
        sigma=0.2,
        nuclear_profile="gaussian",
        small_component_scale=0.0,
    )
    d_full = dirac_sps_edm_perturbative(
        basis,
        c_s=1e-4,
        sigma=0.2,
        nuclear_profile="gaussian",
        small_component_scale=1.0,
    )
    assert abs(d_zero) < 1e-18
    assert abs(d_full) > 1e-20
