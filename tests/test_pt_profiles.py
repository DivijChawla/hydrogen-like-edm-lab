from hydrogen_edm.pt_profiles import convert_sigma_between_profiles, rms_radius_factor


def test_rms_radius_factors_match_expected_values():
    assert abs(rms_radius_factor("gaussian") - (1.5 ** 0.5)) < 1e-12
    assert abs(rms_radius_factor("yukawa") - (12.0 ** 0.5)) < 1e-12


def test_sigma_conversion_roundtrip():
    sigma_g = 0.2
    sigma_y = convert_sigma_between_profiles(sigma_g, "gaussian", "yukawa")
    sigma_back = convert_sigma_between_profiles(sigma_y, "yukawa", "gaussian")
    assert abs(sigma_back - sigma_g) < 1e-12
