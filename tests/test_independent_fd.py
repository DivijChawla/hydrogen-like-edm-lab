import numpy as np

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.hamiltonian import hydrogen_energy_au
from hydrogen_edm.independent_fd import solve_radial_spectrum, z_element_from_fd
from hydrogen_edm.operators import z_matrix_element


def test_fd_bound_state_energies_reasonable():
    spec_s = solve_radial_spectrum(l=0, z_nuc=1.0, r_max=80.0, n_grid=1200, n_states=1)
    spec_p = solve_radial_spectrum(l=1, z_nuc=1.0, r_max=80.0, n_grid=1200, n_states=1)

    assert abs(spec_s.energies[0] - hydrogen_energy_au(1, 1.0)) < 3e-3
    assert abs(spec_p.energies[0] - hydrogen_energy_au(2, 1.0)) < 3e-3


def test_fd_dipole_matches_analytic_1s_2p():
    spec_s = solve_radial_spectrum(l=0, z_nuc=1.0, r_max=80.0, n_grid=1400, n_states=1)
    spec_p = solve_radial_spectrum(l=1, z_nuc=1.0, r_max=80.0, n_grid=1400, n_states=1)
    z_fd = abs(z_element_from_fd(spec_s, 0, 0, spec_p, 0, 0))

    basis = build_nlm_basis(n_max=2, z_nuc=1, m_filter=[0])
    s_1s = [s for s in basis.states if (s.n, s.l, s.m) == (1, 0, 0)][0]
    s_2p = [s for s in basis.states if (s.n, s.l, s.m) == (2, 1, 0)][0]
    z_analytic = abs(z_matrix_element(s_1s, s_2p, 1.0))

    rel_err = abs(z_fd - z_analytic) / z_analytic
    assert rel_err < 3e-2
