# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Added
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
- Adds a reproducible local-exponent crossover analysis that isolates a low-Z to higher-Z sign-flip band in the Dirac-SPS pilot model.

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
