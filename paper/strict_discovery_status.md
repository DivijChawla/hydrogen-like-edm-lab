# Strict Discovery Status (After Dirac-Coulomb Upgrade)

Date: 2026-02-26

## PRL-track pipeline status
- New end-to-end command: `make prl-claim`
- Output contract: `outputs/prl_claim/summary.json`
- Current gate outcome (latest run): `novelty_gate_pass = true`
  - benchmark: pass
  - uncertainty budget threshold: pass
  - fit quality: pass
  - improvement-vs-prior-best: pass
  - literature comparator output: `outputs/prl_claim/literature_compare.json` (`C_S` bound improves over listed prior row in `data/literature/prior_bounds.csv`)
  - direct eEDM comparator output:
    - `outputs/prl_claim/literature_compare_de_only.json` (`de-only` mode against direct eEDM priors in `prior_bounds.csv`)
    - with CI-normalized comparison, current de-only \(d_e\) bound is stronger than listed direct priors.
  - conservative SOTA audit outputs:
    - `outputs/prl_claim/sota_audit_cs.json`
    - `outputs/prl_claim/sota_audit_de.json`
    - with `uq_policy=auto` (literature-only coefficient fits use fit-only meta UQ), both remain stronger than listed joint-fit priors after conservative inflation.
    - `de-only` direct comparator conservative audit:
      - `outputs/prl_claim/sota_audit_de_only.json` (passes vs listed direct priors).
  - exclusion contour artifact:
    - `paper/figs/prl_exclusion_joint.png`
    - generated from analytic Gaussian-likelihood covariance (not black-box ML/LFI).
  - legacy direct-bound calibration gate:
    - `outputs/prl_claim/calibration_gate.json`
    - ACME II and HfF+ direct priors are reproduced in single-row legacy mode to numerical precision.
  - explicit direct-systematics correlation scan:
    - `outputs/prl_claim/correlation_audit/correlation_summary.json`
    - `outputs/prl_claim/correlation_audit/correlation_scan.csv`
    - scans ACME I/II and HfF+ correlation assumptions and reports bound sensitivity.
  - strict hard-claim gate (public "unattackable SOTA" guard):
    - `outputs/prl_claim/hard_claim_gate.json`
    - current result: `hard_claim_pass = false` because correlation-scan all-pass and leave-one-out all-pass conditions fail.
  - caveat: this is a reduced two-parameter (`C_S,d_e`) fit; direct comparison to broader global fits with more nuisance parameters is not apples-to-apples unless parameterization is matched.

## What changed in the physics core
- The Dirac-SPS path now uses stitched, normalized one-electron Dirac-Coulomb radial spinors (`P,Q`) rather than a proxy small-component ansatz.
- Dirac `z`-operator assembly now includes spinor-angular coefficients (not radial-only proxy coupling).
- The old `small_component_scale` parameter is retained only as an explicit ablation control.

## Reproducible upgraded runs
- Relativistic hierarchy/ablation:
  - `outputs/relativistic_ablation_upgraded/summary.json`
- Broad upgraded Dirac scans:
  - `outputs/dirac_sps_novelty_upgraded_broad_n468_gaussian/summary.json`
  - `outputs/dirac_sps_novelty_upgraded_broad_n468_yukawa/summary.json`
- Cross-profile phase audit:
  - `outputs/dirac_profile_phase_audit_upgraded_n468/summary.json`
  - `outputs/dirac_profile_phase_audit_upgraded_n468/claim_audit.md`
- Cross-profile RMS-matched control:
  - `outputs/dirac_profile_phase_audit_upgraded_n468_rmsmatch/summary.json`
  - `outputs/dirac_profile_phase_audit_upgraded_n468_rmsmatch/claim_audit.md`

## What survives after the upgrade
- Relativistic sanity gates pass:
  - Dirac 2p split scaling exponent: `4.0155` (fit range in audit config).
  - Pauli-vs-Dirac 2p split error gate passes for low/intermediate Z in configured range.
  - Small-component ablation behaves consistently (near-zero at scale=0, near-linear between 0.5 and 1.0).
- In the upgraded one-electron Dirac scans:
  - Equal-parameter scan:
    - Gaussian profile: `exp_Z = -0.158` with 90% CI `[-0.262, -0.036]` (negative sign stable across tested thresholds).
    - Yukawa profile: `exp_Z = -0.054` with 90% CI `[-0.173, 0.054]` (sign unresolved).
    - This yields apparent cross-profile phase separation in `exp_Z`.
  - RMS-matched control scan:
    - Yukawa profile shifts to `exp_Z = -0.331` with 90% CI `[-0.450, -0.184]`.
    - Both gaussian and yukawa are then robust-negative in `exp_Z`, and `exp_sigma` intervals overlap.
    - This supports an effective-radius-controlled interpretation of the equal-parameter profile split.

## Strict interpretation boundary
- This is **not** a claim of new fundamental physics.
- It is a stronger, auditable **model-level phase-structure result** in a one-electron Dirac-Coulomb EDM toy framework.
- The strongest upgraded claim is: an effective-radius-controlled breakdown-scaling law remains robust after upgrading to one-electron Dirac-Coulomb radial physics.

## What is still required before PRL-level novelty
- Many-electron relativistic treatment (DHF/MBPT/CI/CC class), not one-electron only.
- Operator realism beyond toy profile choices, with established nuclear/atomic-structure inputs and uncertainty propagation.
- External benchmark closure against established heavy-atom EDM calculations and explicit literature non-overlap.
- Independent implementation replication (separate codebase/team) with matched observables.
