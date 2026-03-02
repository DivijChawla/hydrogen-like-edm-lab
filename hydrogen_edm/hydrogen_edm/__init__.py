"""Hydrogen-like EDM Lab package."""

from .basis_nonrel import NLmState, NonRelBasis, build_nlm_basis
from .basis_dirac import DiracBasis, DiracState, build_dirac_basis
from .collapse import pair_breakdown_maps, pair_breakdown_maps_rms_matched, summarize_abs_log10_mismatch
from .cpv_operators import NuclearModel, OperatorResponse, apply_sign_convention, operator_response_scales
from .crossover import TransitionSummary, breakdown_map_from_scan, detect_transition, fit_expz, sliding_expz
from .dhf import AtomicSystemSpec, default_system_specs, dhf_coefficients, run_dhf_benchmark
from .dirac_sps import dirac_sps_edm_diagonalized, dirac_sps_edm_perturbative
from .fit_global import (
    conservative_bound_with_uq,
    GlobalFitResult,
    c_s_bound,
    compare_to_literature_bounds,
    evaluate_novelty_gate,
    fit_joint_cs_de,
    legacy_single_parameter_bound,
    parameter_bound_from_fit,
    summarize_sota_audit,
)
from .hamiltonian import build_hamiltonian, build_h0
from .independent_fd import FDRadialSpectrum, alpha_1s_from_fd, solve_radial_spectrum, z_element_from_fd
from .inference import LinearEstimate, interval_68, weighted_linear_coupling_estimate
from .mbpt import BasisExtrapolation, MBPTCorrection, MBPTModel, apply_mbpt2, extrapolate_nmax
from .many_electron import build_configuration, many_electron_edm_diagonalized, many_electron_edm_perturbative
from .manybody_surrogate import SurrogateCorrelationModel, apply_surrogate_layers, surrogate_factors
from .observables import (
    induced_dipole,
    polarizability_1s,
    polarizability_1s_discrete,
    polarizability_1s_exact,
    pt_induced_edm_perturbative,
    stark_n2_expected_shifts,
)
from .pt_profiles import convert_sigma_between_profiles, rms_radius_factor
from .relativistic_models import (
    dirac_energy_au,
    nonrel_energy_au,
    pauli_2p_fine_splitting_au,
    pauli_fine_structure_energy_au,
)
from .rpa import RPACorrection, RPAModel, apply_rpa
from .solver import diagonalize
from .uq import UncertaintyBreakdown, blind_scale, build_uncertainty_breakdown, summarize_from_coeff_scan

__all__ = [
    "NLmState",
    "NonRelBasis",
    "DiracState",
    "DiracBasis",
    "pair_breakdown_maps",
    "pair_breakdown_maps_rms_matched",
    "summarize_abs_log10_mismatch",
    "NuclearModel",
    "OperatorResponse",
    "operator_response_scales",
    "apply_sign_convention",
    "TransitionSummary",
    "breakdown_map_from_scan",
    "fit_expz",
    "sliding_expz",
    "detect_transition",
    "build_nlm_basis",
    "build_dirac_basis",
    "AtomicSystemSpec",
    "default_system_specs",
    "dhf_coefficients",
    "run_dhf_benchmark",
    "build_h0",
    "build_hamiltonian",
    "FDRadialSpectrum",
    "LinearEstimate",
    "GlobalFitResult",
    "solve_radial_spectrum",
    "z_element_from_fd",
    "alpha_1s_from_fd",
    "weighted_linear_coupling_estimate",
    "interval_68",
    "fit_joint_cs_de",
    "legacy_single_parameter_bound",
    "c_s_bound",
    "parameter_bound_from_fit",
    "conservative_bound_with_uq",
    "compare_to_literature_bounds",
    "summarize_sota_audit",
    "evaluate_novelty_gate",
    "diagonalize",
    "polarizability_1s",
    "polarizability_1s_discrete",
    "polarizability_1s_exact",
    "induced_dipole",
    "pt_induced_edm_perturbative",
    "dirac_sps_edm_perturbative",
    "dirac_sps_edm_diagonalized",
    "build_configuration",
    "many_electron_edm_perturbative",
    "many_electron_edm_diagonalized",
    "SurrogateCorrelationModel",
    "surrogate_factors",
    "apply_surrogate_layers",
    "stark_n2_expected_shifts",
    "rms_radius_factor",
    "convert_sigma_between_profiles",
    "nonrel_energy_au",
    "pauli_fine_structure_energy_au",
    "dirac_energy_au",
    "pauli_2p_fine_splitting_au",
    "RPACorrection",
    "RPAModel",
    "apply_rpa",
    "MBPTCorrection",
    "MBPTModel",
    "BasisExtrapolation",
    "apply_mbpt2",
    "extrapolate_nmax",
    "UncertaintyBreakdown",
    "build_uncertainty_breakdown",
    "summarize_from_coeff_scan",
    "blind_scale",
]
