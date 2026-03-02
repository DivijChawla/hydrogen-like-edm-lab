# PRL Letter Draft (Claim Track)

## Headline Claim
This analysis sets an updated bound on the scalar-pseudoscalar coupling parameter \(C_S\) using a joint \(C_S,d_e\) fit under the declared calibration and uncertainty controls.

## Main Figure Set
1. Calibration matrix (Cs/Tl/Fr): ionization, E1, HFS, polarizability residuals.
2. CPV coefficient hierarchy: DHF -> RPA -> MBPT2 with basis convergence.
3. Joint \(C_S,d_e\) likelihood contours and 95% bound projection.
4. Novelty gate summary (improvement factor, UQ total, pass/fail components).

## Inference Method (Reviewer-Facing)
- No black-box ML is used for headline bounds.
- Inference is analytic generalized least squares with explicit covariance matrix, equivalent to a Gaussian likelihood with closed-form estimator.
- Confidence contours are drawn from the fitted covariance (\(\Delta\chi^2\) thresholds for 2 dof).
- Fit-mode ladder (`joint`, `cs-only`, `de-only`) is reported to expose nuisance-dependence rather than hide it.
- A conservative audit inflates nominal bounds by total theory-UQ fraction before SOTA comparison.

## Physics Significance (PRL Framing)
- The key physics output is a tighter exclusion region in \((C_S,d_e)\) space under explicit assumptions and uncertainty closure.
- The result is meaningful because each ingredient is auditable: operator definitions, nuclear model controls, calibration gates, covariance handling, and assumption ladder.
- The claim is not “AI found a bound”; the claim is “covariance-controlled EFT parameter exclusion from a transparent likelihood pipeline.”
- Bound-ranking statements are restricted to matched fit mode and parameter closure.

## Main Table
Single decisive table with:
- bound value
- CI level
- prior-best bound
- improvement factor
- uncertainty decomposition
- gate pass/fail status

## Claim Boundary (mandatory)
This work is a reproducible methods-and-bounds pipeline with many-body-inspired surrogate layers. It does not claim discovery of new fundamental physics unless the preregistered novelty gate passes with all benchmark and uncertainty criteria satisfied.
