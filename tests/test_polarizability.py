from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.observables import polarizability_1s_discrete, polarizability_1s_exact
from hydrogen_edm.operators import build_z_matrix


def test_ground_state_polarizability_bound_sum_and_exact_value():
    basis = build_nlm_basis(n_max=12, z_nuc=1)
    z_op = build_z_matrix(basis)
    alpha_discrete = polarizability_1s_discrete(basis, z_op)
    alpha_exact = polarizability_1s_exact(1)

    # Discrete bound-state contribution converges near 3.657 for hydrogen.
    assert abs(alpha_discrete - 3.657) < 0.04
    assert abs(alpha_exact - 4.5) < 1e-12
