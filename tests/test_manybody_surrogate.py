from hydrogen_edm.many_electron import OrbitalOccupation
from hydrogen_edm.manybody_surrogate import apply_surrogate_layers, surrogate_factors


def test_surrogate_factors_are_enhancements_and_hierarchical():
    orb = OrbitalOccupation(n=3, l=0, occupancy=1.0, label="3s")
    f_rpa, f_sigma = surrogate_factors(z_nuc=37, orbital=orb)
    assert f_rpa > 1.0
    assert f_sigma > 1.0
    assert (f_sigma - 1.0) < (f_rpa - 1.0)


def test_apply_surrogate_layers_single_shell_matches_expected_scaling():
    orb = OrbitalOccupation(n=2, l=1, occupancy=1.0, label="2p")
    shell = {"2p": 2.5e-6}
    out = apply_surrogate_layers(shell_contributions_dhf=shell, config=(orb,), z_nuc=20)
    assert out.d_dhf == shell["2p"]
    assert out.d_sigma > out.d_rpa > out.d_dhf > 0.0
