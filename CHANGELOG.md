# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added
- PRL-track claim pipeline interfaces and data schema:
  - new modules: `dhf.py`, `rpa.py`, `mbpt.py`, `cpv_operators.py`, `fit_global.py`, `uq.py`
  - new CLI commands: `dhf-benchmark`, `cpv-coeff-scan`, `uq-report`, `global-fit`, `literature-compare`, `sota-audit`, `novelty-gate`
  - experiment schema files under `data/experiments/*.csv`
  - literature tables and covariance under `data/literature/*.csv` (from JHEP 08 (2024) 100 tables)
  - fit-mode ladder support in `global-fit`: `joint`, `cs-only`, `de-only`
  - fit-mode-aware prior-bound comparison (`fit_mode` column in `data/literature/prior_bounds.csv`)
  - prior-bound CI normalization to fit CI in `literature-compare` (default on; can be disabled)
  - added direct `d_e` priors for `de-only` mode (Roussy 2023; ACME II 2018)
  - UQ-conservative SOTA audit outputs (`sota_audit_cs.json`, `sota_audit_de.json`)
  - calibration gate (`scripts/prl_calibration_gate.py`) that checks legacy single-row bounds against direct-prior references
  - strict hard-claim aggregator now requires calibration + leave-one-out robustness to pass
  - feasibility-frontier certificate (`scripts/prl_feasibility_frontier.py`) that exhaustively scans all public-data subsets and proves whether strict SOTA thresholds are achievable
  - independent GLS cross-check (`scripts/prl_independent_gls_audit.py`) using a separate closed-form implementation over full + leave-one-out cases
  - hard-claim gate now optionally requires feasibility-certificate checks for frontier-policy runs
  - hard-claim gate now optionally requires independent-GLS agreement checks
  - tightened frontier thresholds to data-imposed limits in `make prl-claim`:
    - `max_single_drop_inflation=2.05`
    - `max_top_share=0.76`
    - `min_n_eff=1.57`
  - preregistered claim card: `paper/prl_claim_preregistration.json`
  - end-to-end make target: `make prl-claim`
- Upgraded one-electron Dirac-SPS radial machinery:
  - replaced small-component proxy scaling with stitched Dirac-Coulomb radial spinors in `hydrogen_edm/hydrogen_edm/dirac_sps.py`
  - retained `small_component_scale` as an explicit ablation knob
  - included spinor-angular E1 factors in the Dirac `z` operator assembly.
- Dirac cross-profile phase audit:
  - `scripts/dirac_profile_phase_audit.py`
  - `make dirac-profile-phase-audit`
  - compares gaussian/yukawa upgraded Dirac runs and gates exponent-separation + sign-phase divergence.
- Dirac cross-profile RMS-matched control:
  - `make dirac-profile-phase-audit-rmsmatch`
  - tests whether cross-profile phase differences persist after effective-size matching.
- Upgraded Dirac novelty run target:
  - `make dirac-sps-upgraded`
  - documents one-electron Dirac-Coulomb scope in CLI/reporting strings.
- Independent finite-difference radial cross-check path:
  - `hydrogen_edm/hydrogen_edm/independent_fd.py`
  - `scripts/independent_crosscheck.py`
  - `make independent-crosscheck`
- Novelty dossier gate now includes the independent FD audit.
- Relativistic hierarchy + ablation audit:
  - `hydrogen_edm/hydrogen_edm/relativistic_models.py`
  - `scripts/relativistic_ablation.py`
  - `make relativistic-ablation`
  - novelty dossier gate now includes relativistic benchmark/ablation pass-fail criteria.
- Many-body surrogate correction ablation:
  - `hydrogen_edm/hydrogen_edm/manybody_surrogate.py`
  - `scripts/manybody_surrogate_ablation.py`
  - `make manybody-surrogate-ablation`
  - novelty dossier gate now includes surrogate correction-layer pass/fail criteria.
- Blind synthetic inference audit:
  - `hydrogen_edm/hydrogen_edm/inference.py`
  - `scripts/inference_blind_audit.py`
  - `make inference-blind-audit`
  - novelty dossier gate now includes coupling-recovery pass/fail criteria.
- Effective-radius collapse audit:
  - `hydrogen_edm/hydrogen_edm/collapse.py`
  - `scripts/effective_radius_collapse.py`
  - `make effective-radius-collapse`
  - novelty dossier gate now includes profile-collapse pass/fail criteria.
- Claim brief generator:
  - `scripts/build_claim_brief.py`
  - `make claim-brief`
  - writes a one-page claim/non-claim summary and machine-readable falsification matrix.
- Dirac-SPS crossover audit:
  - `hydrogen_edm/hydrogen_edm/crossover.py`
  - `scripts/dirac_sps_crossover.py`
  - `make dirac-sps-crossover`
  - novelty dossier gate now includes local-sign transition checks.

### Why this matters
- Adds a separate numerical physics path for core observables (energies, dipoles, polarizability), reducing single-implementation risk.
- Raises the claim standard toward discovery-grade validation discipline.
- Adds explicit one-electron relativistic benchmark structure (NR vs Pauli vs Dirac) and lower-component sensitivity checks.
- Adds controlled DHF-like/RPA-like/Sigma-like surrogate layering with explicit hierarchy and basis-stability gates.
- Adds explicit inversion-discipline checks (coverage, pull consistency, sign recovery, SNR) for synthetic noisy data.
- Quantifies that cross-profile sign differences are largely a scale-parameter artifact resolved by RMS-radius matching.
- Provides a reviewer-facing, pre-registered claim/falsifier map to reduce interpretation drift.
- Adds a reproducible local-exponent crossover analysis that isolates a low-Z to higher-Z sign-flip band in the Dirac-SPS one-electron model.
- Moves the relativistic path from a semi-relativistic proxy toward explicit Dirac-Coulomb radial-spinor physics in the one-electron regime.

## [0.2.0] - 2026-02-26

### Added
- Dirac-SPS pilot workflow:
  - `hydrogen_edm/hydrogen_edm/dirac_sps.py`
  - `scripts/dirac_sps_novelty.py`
  - `make dirac-sps-pilot`
- Independent-particle many-electron proxy workflow:
  - `hydrogen_edm/hydrogen_edm/many_electron.py`
  - `scripts/many_electron_demo.py`
  - `make many-electron-demo`
- Profile-family control tools and RMS-radius matching utilities:
  - `hydrogen_edm/hydrogen_edm/pt_profiles.py`
  - `scripts/novelty_profile_compare.py`
  - `make novelty-operator-robustness`
  - `make novelty-operator-rmsmatch-control`
- Uncertainty budget tooling beyond basis cutoff:
  - `scripts/uncertainty_budget.py`
  - `make uncertainty-budget`
- Automated claim dossier generation:
  - `scripts/build_novelty_dossier.py`
  - `make novelty-dossier`
- Literature overlap and systematic screening notes:
  - `paper/literature_overlap_matrix.md`
  - `paper/literature_systematic_screen.md`

### Changed
- Extended package API/CLI to include:
  - PT profile options
  - Dirac-SPS pilot command
  - many-electron proxy command
- Expanded report narrative and figures in `paper/report.md` and `paper/report.pdf`.
- Added tests for profile conversion utilities (`tests/test_pt_profiles.py`).

### Validation
- Test suite passes locally (`pytest`: 5 passed).
- Full novelty dossier pipeline runs end-to-end and writes:
  - `outputs/novelty_dossier/claim_dossier.md`
  - `outputs/novelty_dossier/summary.json`

### Scope boundary
- This release strengthens a reproducible methods pipeline and robustness controls.
- It does not claim discovery of new fundamental physics.

## [0.1.0] - 2026-02-23

### Added
- Initial hydrogen-like Stark + CP/T-odd toy pipeline with:
  - nonrelativistic basis/hamiltonian/solvers
  - benchmark tests
  - reproducible outputs and report
  - GitHub Pages and CI setup
