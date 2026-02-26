import numpy as np

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.operators import build_z_matrix


def test_z_selection_rules_hold():
    basis = build_nlm_basis(n_max=4, z_nuc=1)
    z = build_z_matrix(basis)

    nz = np.argwhere(np.abs(z) > 1e-12)
    for i, j in nz:
        if i == j:
            continue
        si = basis.states[i]
        sj = basis.states[j]
        assert si.m == sj.m
        assert abs(si.l - sj.l) == 1
