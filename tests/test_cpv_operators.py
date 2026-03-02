import numpy as np

from hydrogen_edm.cpv_operators import (
    NuclearModel,
    apply_sign_convention,
    fermi_density,
    gaussian_density,
    nuclear_rms_radius,
    operator_response_scales,
)


def _norm_check(rho_fn):
    r = np.geomspace(1e-7, 4.0, 6000)
    rho = rho_fn(r)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(4.0 * np.pi * trap((r * r) * rho, r))


def test_density_normalization_gaussian_and_fermi_close_to_unity():
    n_g = _norm_check(lambda r: gaussian_density(r, 0.12))
    n_f = _norm_check(lambda r: fermi_density(r, 0.11, 0.02))
    assert abs(n_g - 1.0) < 3e-3
    assert abs(n_f - 1.0) < 3e-3


def test_sign_convention_flip_is_explicit():
    x = 3.2e-7
    assert apply_sign_convention(x, "atomic") == x
    assert apply_sign_convention(x, "legacy") == -x


def test_operator_response_returns_positive_scales():
    model = NuclearModel(profile="fermi", sigma=0.12, c_fermi=0.11, a_fermi=0.02)
    out = operator_response_scales(55, model)
    assert out.k_cs_scale > 0.0
    assert out.k_de_scale > out.k_cs_scale
    rms = nuclear_rms_radius("fermi", 0.12, 0.11, 0.02)
    assert rms > 0.0
