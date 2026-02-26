import numpy as np

from hydrogen_edm.observables import n2_stark_numeric_shifts, stark_n2_expected_shifts


def test_n2_stark_pattern_matches_first_order_result():
    e_field = 1e-4
    num = n2_stark_numeric_shifts(e_field, z_nuc=1)
    exp = stark_n2_expected_shifts(e_field, z_nuc=1)

    assert np.allclose(num, exp, atol=5e-7, rtol=1e-3)
