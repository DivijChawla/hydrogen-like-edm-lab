# Discovery-Track Plan (From Methods to Real Novelty Claim)

This document defines what must be true before making a claim of new fundamental-physics insight.

## Current State (post-v0.2.x upgrades)

- Strong: reproducible pipeline, benchmark recovery, independent FD cross-check, one-electron relativistic hierarchy audit, surrogate many-body correction-layer audit, blind synthetic inference gates, an effective-radius collapse audit for cross-profile interpretation control, and a Dirac-SPS local-sign crossover audit.
- Not yet sufficient for discovery: no full relativistic many-body treatment (DHF/MBPT/CI/CC numerics), no realistic operator set with competitive uncertainties, no external cross-code/experiment replication.

## Non-Negotiable Requirements for a Discovery-Level Claim

1. **Physics model completeness**
- Implement relativistic many-body atomic structure for heavy atoms (e.g., DHF + RPA/MBPT, and ideally CI+MBPT/CC benchmarks).
- Use standard CP/T-odd operators (electron EDM, scalar-pseudoscalar, tensor, Schiff-moment channels as applicable).
- Include realistic finite nuclear density and consistent operator regularization.

2. **Uncertainty quantification at publication standard**
- Separate and report:
  - basis/box/truncation error,
  - many-body correlation truncation error,
  - nuclear model uncertainty,
  - numerical integration/discretization error,
  - operator-matching/systematic EFT uncertainty.
- Require a complete error budget with dominant systematics identified and sensitivity scans documented.

3. **External validation**
- Reproduce at least one published benchmark table/figure for a known system with compatible assumptions.
- Cross-check one key output with an independent implementation or independent method.

4. **Claim robustness**
- Show result stability under method variants, basis changes, and operator-parameter changes.
- Pre-register claim criteria (what would falsify the claim) and include all negative/null checks.

5. **Scope of novelty**
- Claim novelty in one of these defensible forms:
  - new computational method with verified advantage,
  - new bound/constraint under accepted modeling assumptions,
  - new scaling relation confirmed across realistic models and uncertainty control.

## Minimal Publishable Upgrade Path

### Phase A: realism upgrade
- Move from pilot Dirac proxy to full relativistic radial machinery where matrix elements are physically consistent in the same basis.
- Add one heavy-atom reference case with literature comparators.

### Phase B: many-body upgrade
- Add correlation corrections (RPA/MBPT-level at minimum).
- Provide ablation study: DHF only vs +RPA vs +MBPT.

### Phase C: external credibility
- Independent cross-check (second code path or collaborator reproduction).
- Freeze release + archive reproducibility artifact (inputs, scripts, environment, exact commit/tag).

## Gating Criteria for Saying “Potentially Novel”

All items below must pass:
- Benchmark reproduction error within target tolerance (predefined).
- Dominant uncertainty sources quantified and not swamping claimed effect.
- Claim survives all planned robustness/falsification tests.
- Cross-implementation agreement within uncertainty.
- Clear distinction between model-dependent and model-robust conclusions.

If any item fails, claim remains “promising methods result,” not “new fundamental discovery.”
