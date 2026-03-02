# PRL Supplement Draft (Reproducibility + Validation)

## S1. Operator Definitions and Conventions
- eEDM and scalar-pseudoscalar operator parameterization.
- Explicit sign-convention mapping and cross-check tests.

## S2. Finite Nuclear Models
- Gaussian and Fermi families.
- Effective-radius controls and sensitivity scans.

## S3. Many-Body Layering
- DHF-like baseline.
- RPA and MBPT2 correction layers.
- Basis extrapolation and stability checks.

## S4. External Calibration
- Dataset schema and sources used in this repo.
- Observable-by-observable residuals and pass/fail criteria.

## S5. Global Fit and Covariance
- Joint \(C_S,d_e\) linear model.
- Correlated-systematics covariance blocks.
- Blind/unblind workflow.

## S6. Uncertainty Budget
- Basis, correlation, nuclear model, numerical, fit-model components.
- Dominant-source stress tests.

## S7. Claim Gate and Falsifiers
- Preregistered thresholds from `paper/prl_claim_preregistration.json`.
- Full gate matrix and automatic fallback condition.

## S8. Reproducibility Recipe
- One command: `make prl-claim`
- Output contract: `outputs/prl_claim/summary.json`
