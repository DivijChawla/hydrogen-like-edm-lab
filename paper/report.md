# Hydrogen-like EDM Lab: from Stark Effect to CP/T-odd Energy Shifts

## Abstract
This repository implements a reproducible mini-theory pipeline for hydrogen-like atoms in atomic units. The pipeline has two goals: (i) recover standard Stark-effect benchmarks as a controlled sanity check, and (ii) introduce a parity-odd toy CP/T-violating perturbation to compute induced atomic dipole signals with two independent numerical pathways. We work in a truncated non-relativistic basis \(|n l m\rangle\), use analytic hydrogenic radial wavefunctions, and evaluate matrix elements from explicit angular and radial factors. The Stark sector reproduces exact selection rules and the \(n=2\) linear splitting pattern. For \(\alpha(1s)\), the bound-state sum converges to the known discrete contribution while the exact \(9/2\,a_0^3\) is recovered by including the known continuum piece. In the CP/T-odd sector we use a finite-range odd operator
\[
H_{PT}=g_{PT}\,\rho_\sigma(r)\,z,\qquad
\rho_\sigma(r)=\frac{e^{-(r/\sigma)^2}}{\pi^{3/2}\sigma^3},
\]
which mixes opposite parity states (e.g. \(s\leftrightarrow p\)) and induces a nonzero EDM proxy. Perturbative sums and direct truncated-basis diagonalization agree at the \(<10^{-10}\) level for converged cutoffs in this setup. We also compare narrow and wider regulator widths as a toy finite-size sensitivity study (Schiff-like intuition).

## 1. Scope, Approximations, and Observables

### 1.1 Working assumptions
- Non-relativistic single-electron hydrogenic Hamiltonian with fixed nuclear charge \(Z\).
- Atomic units throughout (\(\hbar=m_e=e=a_0=1\)).
- Truncated bound basis \(|n l m\rangle\) with cutoff \(n\le n_{\max}\).
- External static electric field \(E\hat z\) via \(H_{Stark}=-Ez\).
- Toy CP/T-odd operator (pedagogical, not full EFT matching): \(H_{PT}=g_{PT}\rho_\sigma(r)z\).

### 1.2 Why this toy operator
A purely scalar short-range perturbation does not mix parity in this spinless model. The explicit odd factor \(z=r\cos\theta\) enforces opposite-parity mixing with \(\Delta l=\pm1,\Delta m=0\), making EDM induction transparent while keeping matrix elements analytically controlled.

### 1.3 Observables
We compute:
1. Stark shifts \(\Delta E(E)\), including \(n=2\) first-order pattern.
2. Ground-state static polarizability via second order:
\[
\Delta E_{1s}^{(2)}=-\tfrac12\alpha E^2.
\]
3. Atomic EDM proxy (a.u.)
\[
d_{atom}=-\langle z\rangle.
\]
4. CP/T-odd EDM from two paths:
- **Path 1 (perturbative sum)**
\[
d_{atom}^{(1)}=-2\sum_{n\neq0}\frac{\langle0|z|n\rangle\langle n|H_{PT}|0\rangle}{E_0-E_n}.
\]
- **Path 2 (direct diagonalization)**: diagonalize \(H_0+H_{Stark}+H_{PT}\), pick adiabatic ground state, evaluate \(-\langle z\rangle\).

## 2. Matrix Elements and Implementation Details

### 2.1 Unperturbed spectrum and radial wavefunctions
We use
\[
E_n=-\frac{Z^2}{2n^2},
\]
and analytic
\[
R_{nl}(r)=\left(\frac{2Z}{n}\right)^{3/2}
\sqrt{\frac{(n-l-1)!}{2n(n+l)!}}
\,e^{-\rho/2}\rho^lL_{n-l-1}^{2l+1}(\rho),\quad \rho=\frac{2Zr}{n}.
\]
Radial integrals are evaluated by adaptive quadrature with deterministic tolerances and cached by quantum numbers.

### 2.2 Angular algebra for \(z=r\cos\theta\)
For spherical harmonics,
\[
\langle Y_l^m|\cos\theta|Y_{l'}^{m'}\rangle\neq0
\iff m'=m,\; l'=l\pm1,
\]
with closed-form coefficients implemented in `angular.py`. This supplies exact selection rules used in tests.

### 2.3 Toy CP/T-odd matrix elements
With \(H_{PT}=g_{PT}\rho_\sigma(r)z\), matrix elements factorize:
\[
\langle n l m|H_{PT}|n'l'm'\rangle=g_{PT}
\langle Y_l^m|\cos\theta|Y_{l'}^{m'}\rangle
\int_0^\infty dr\,r^3\rho_\sigma(r)R_{nl}(r)R_{n'l'}(r).
\]
The same angular selection rules appear as in Stark coupling, so parity mixing is explicit.

## 3. Validation: Stark Physics Benchmarks

### 3.1 Selection rules
A matrix scan of nonzero \(z\)-operator entries finds **0 violations** of \(\Delta l=\pm1,\Delta m=0\) (`outputs/validation.json`).

### 3.2 \(n=2\) Stark splitting
Analytic first-order hydrogenic result:
\[
\Delta E_{n=2}=\{-3E/Z,0,0,+3E/Z\}.
\]
For \(E=10^{-4}\) and \(Z=1\), numerics give
\[
(-2.99992595\times10^{-4},\;0,\;0,\;+3.00007393\times10^{-4}),
\]
with max absolute error \(7.4\times10^{-9}\), matching the expected linear pattern.

### 3.3 Ground-state polarizability
The truncated **bound-only** sum converges to
\[
\alpha_{1s}^{\text{bound}}\approx3.64824,
\]
while the exact hydrogen value is
\[
\alpha_{1s}^{\text{exact}}=\frac{9}{2}=4.5.
\]
Difference \(\approx0.85176\) is the continuum contribution absent in a bound-only \(|nlm\rangle\) truncation. The repo reports both quantities explicitly.

### 3.4 Figure
![Stark validation](figs/stark_validation.png)

Left: numeric and analytic \(n=2\) Stark branches vs \(E\). Right: quadratic \(1s\) energy response and extracted slope.

## 4. CP/T-odd Results

### 4.1 Basis convergence
For \(g_{PT}=5\times10^{-4},\sigma=0.35\), the EDM proxy converges rapidly with \(n_{\max}\). At \(n_{\max}=14\):
- perturbative: \(d_{atom}=4.200718\times10^{-6}\),
- diagonalized: \(d_{atom}=4.200718\times10^{-6}\).
Agreement is at floating-point precision in this benchmark.

![CP/T-odd convergence](figs/pt_convergence.png)

### 4.2 Scaling with coupling and \(Z\)
The scan shows near-linear \(|d_{atom}|\propto g_{PT}\), as expected from first-order odd mixing. For fixed \(g_{PT}=5\times10^{-4}\), the signal decreases across \(Z=1\to8\) in this non-relativistic toy setup:
- \(d(Z=1)=4.200718\times10^{-6}\),
- \(d(Z=8)=6.637628\times10^{-7}\).

![Scaling with Z and coupling](figs/scaling_z_and_coupling.png)

### 4.3 Toy finite-size sensitivity (Schiff-style intuition)
The left panel compares two regulator widths:
- wider finite profile \(\sigma=0.35\),
- near-pointlike profile \(\sigma=0.08\).

Different short-distance profiles shift the predicted EDM magnitude, demonstrating sensitivity to nuclear-scale modeling in this toy context. This is not a full Schiff theorem derivation, but it captures the practical cancellation/sensitivity theme: short-range operator structure and finite-size treatment matter.

## 5. Reproducibility and CLI Workflow

### 5.1 One-command regeneration
```bash
make all
```
Generates:
- figures in `paper/figs/`,
- benchmark JSON in `outputs/validation.json`,
- CP/T scan table in `outputs/pt_basis_scan.csv`.

### 5.2 Core CLI examples
```bash
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli stark --n-max 14 --e-field 1e-4
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli pt-edm --n-max 12 --g-pt 5e-4 --sigma 0.35
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli make-figures --output-dir paper/figs
```

### 5.3 Determinism controls
- Fixed truncation inputs in scripts/Makefile.
- Cached radial integrals.
- Deterministic quadrature tolerances.
- No stochastic sampling in core solver.

## 6. Limitations and Path to Real EDM Interpretation

1. **Operator realism**: the implemented odd operator is pedagogical. Real atomic EDM analyses use relativistic operators (electron EDM, scalar-pseudoscalar, tensor, etc.) with many-body enhancement.
2. **Relativity**: heavy-atom enhancement scales are fundamentally Dirac-level effects not captured here.
3. **Continuum and correlation**: the bound-only \(|nlm\rangle\) truncation omits continuum in direct sums and has no electron-electron correlation.
4. **Nuclear modeling**: finite-size sensitivity shown here is schematic; full Schiff screening requires charge redistribution and many-body consistency.
5. **From atoms to molecules**: realistic EDM constraints rely on molecular effective fields, rovibrational structure, and precision-systematics pipelines.

## 7. Practical Next Steps

1. Replace toy \(H_{PT}\) with a Dirac scalar-pseudoscalar operator
\(iC_S\gamma_0\gamma_5\rho_N(r)\) in a \(|n\kappa m\rangle\) basis.
2. Add continuum pseudo-states or Green-function methods for exact polarizability and CP-odd sums without explicit truncation bias.
3. Add a minimal two-electron model (or mean-field atom) to expose screening/correlation structure beyond one-electron hydrogenic physics.
4. Connect synthetic measurement inversion (infer \(g_{PT}\)) to uncertainty propagation and priors.

## 8. Novelty-Hunt Extension (Claim Readiness Audit)

To move from benchmark reproduction toward a candidate discovery claim, we ran several additional stratified scans over \((Z,n_{\max},\sigma,g_{PT})\), all at \(E=0\), and compared fitted breakdown exponents across scan designs.

### 8.1 Boundary extraction protocol

Define the relative method discrepancy
\[
\delta_{\text{gap}}=\frac{|d_{\text{diag}}-d_{\text{pert}}|}{|d_{\text{diag}}|}.
\]
At a fixed threshold \(\delta_{\text{gap}}\le10^{-5}\), define \(g_{\text{break}}\) as the largest coupling inside perturbative agreement.

Default broad scan (`outputs/novelty_hunt/`):
- grid: \(Z=\{1,2,3,4,6,8,10,12\}\), \(n_{\max}=\{10,12,14\}\), \(\sigma=\{0.06,0.08,0.12,0.20,0.35\}\), 61 log-spaced \(g_{PT}\) values;
- rows: 7320; extracted boundary points: 120;
- linearity check: median CV\((d/g)=1.90\times10^{-4}\), max CV\((d/g)=6.29\times10^{-4}\);
- basis invariance on extracted boundary: \(\mathrm{median}\big(\max g_{\text{break}}/\min g_{\text{break}}\big)=1.0\), max ratio \(=1.0\) across all \((Z,\sigma)\) groups.

Additional stress scans:
- fixed-\(n_{\max}\) wide-\(\sigma\) scan (`outputs/novelty_hunt_focused/`, 8591 rows),
- fixed-\(n_{\max}\) stable-\(\sigma\) scan (`outputs/novelty_hunt_focused_stable/`, 8019 rows),
- same stable-\(\sigma\) scan with fine \(g\)-resolution (`outputs/novelty_hunt_focused_fineg/`, 19899 rows).

![Novelty breakdown map](figs/novelty_breakdown_heatmap.png)

![Method gap vs coupling](figs/novelty_method_gap_vs_g.png)

### 8.2 Scaling evidence under stress tests

We fit
\[
g_{\text{break}} \propto Z^{a}\sigma^{b}n_{\max}^{c}
\]
(dropping \(n_{\max}\) when only one cutoff is scanned), with bootstrap intervals.

Cross-scan outcome:
- \(a\) (the \(Z\) exponent) is consistently negative in all **single-profile Gaussian** scan variants, with threshold sign-consistency \(=1.0\).
- \(b\) (the \(\sigma\) exponent) is not stable across de-biased scan designs; confidence intervals cross zero in focused runs.
- \(c\) is consistent with cutoff-independence on the default grid (boundary ratios exactly 1 across \(n_{\max}=10,12,14\)).

For the default broad scan at threshold \(10^{-5}\):
\[
a=-0.701\;[{-0.848},\,-0.568],\quad
b=-0.325\;[{-0.526},\,-0.129],\quad
c\approx0\;[{-0.667},\,0.757].
\]
For fixed-\(n_{\max}\) fine-\(g\) scan:
\[
a=-0.272\;[{-0.451},\,-0.065],\quad
b=0.085\;[{-0.127},\,0.318].
\]
This motivates a conservative conclusion: \(Z\)-scaling is robustly nontrivial; \(\sigma\)-scaling is currently model/regime dependent.

![Exponent stability vs threshold](figs/novelty_exponent_threshold_stability.png)

![Exponent comparison across scan designs](figs/novelty_scan_design_exponent_comparison.png)

### 8.3 Cross-profile operator robustness

We then repeated the same default grid for a second short-range profile
\[
\rho^{Y}_\sigma(r)\propto e^{-r/\sigma}
\]
(`pt_profile=yukawa`) and compared against the Gaussian profile run (`pt_profile=gaussian`).

At threshold \(10^{-5}\):
- Gaussian profile:
\[
a=-0.701\;[{-0.848},\,-0.568],\quad
b=-0.325\;[{-0.526},\,-0.129].
\]
- Yukawa profile:
\[
a=+0.313\;[{+0.142},\,{+0.477}],\quad
b=+0.538\;[{+0.378},\,{+0.704}].
\]

Both profiles are internally sign-stable across threshold sweeps, but with opposite signs in this **equal-\(\sigma\)** comparison.

Important control: these profiles do not share the same effective radius for equal numeric \(\sigma\).  
For the implemented normalizations, \(\sqrt{\langle r^2\rangle}_{\text{gauss}}=\sqrt{3/2}\,\sigma\), while \(\sqrt{\langle r^2\rangle}_{\text{yukawa}}=\sqrt{12}\,\sigma\).  
We therefore repeated Yukawa scans with RMS-matched values \(\sigma_Y=\sigma_G/\sqrt{8}\).

RMS-matched Yukawa result:
\[
a=-0.665\;[{-0.817},\,-0.520],\quad
b=-0.301\;[{-0.520},\,-0.102].
\]

After radius matching, Gaussian and Yukawa signs align and fitted exponents are numerically close. This indicates that the earlier sign inversion is primarily a scale-definition effect, and the more robust toy-model statement is an **effective-radius controlled scaling law**.

![Z exponent by operator profile](figs/novelty_operator_profile_comparison.png)

![Z exponent by operator profile (RMS-matched)](figs/novelty_operator_profile_comparison_rmsmatch.png)

### 8.4 Claim status

- **Supported now**:
  - reproducible extraction of a perturbative-breakdown surface,
  - strong within-profile sign-stable scaling behavior,
  - profile-robust negative \(Z\)-scaling after RMS radius matching across profile families,
  - cutoff-independence of the boundary on the default \(n_{\max}\) grid.
- **Not yet defensible as a strong novelty claim**:
  - full universal exponent law beyond the tested profile family/control,
  - mapping from toy profiles to realistic EDM operators,
  - literature non-overlap argument,
  - transfer beyond this one-electron toy model (Dirac + many-body + molecular EDM systems).

### 8.5 Falsification-gate dossier

A machine-generated claim dossier is produced at:
- `outputs/novelty_dossier/claim_dossier.md`
- `outputs/novelty_dossier/summary.json`

Current gate status: **all PASS** for the toy-model claim stated above.
Key passing controls include:
- baseline Stark/selection-rule sanity gates,
- raw cross-profile sign inversion (equal numeric \(\sigma\)),
- RMS-matched realignment with small exponent deltas (\(\Delta a\approx 0.035\), \(\Delta b\approx 0.024\)).

This makes the claim auditable and falsifiable rather than narrative-only.

### 8.6 Independent finite-difference cross-check

To reduce single-implementation risk, we added a separate radial finite-difference (FD) solver (`hydrogen_edm/hydrogen_edm/independent_fd.py`) and compared it to the analytic matrix-element path.

Current FD audit (`outputs/independent_crosscheck/summary.json`):
- \(E_{1s}^{FD}=-0.499888\) vs exact \(-0.5\) (abs error \(1.12\times 10^{-4}\)),
- \(|\langle 1s|z|2p_0\rangle|_{FD}=0.745163\) vs analytic \(0.744936\) (relative error \(3.05\times10^{-4}\)),
- \(\alpha_{1s}^{FD,\text{bound+box}}\!=4.501954\) vs exact \(4.5\) (relative error \(4.34\times10^{-4}\)).

All FD gates pass in `outputs/independent_crosscheck/claim_audit.md`.
This is still not a many-body relativistic benchmark, but it materially improves physics-side validation rigor.

![FD polarizability cumulative convergence](figs/fd_alpha_cumulative.png)

### 8.7 Relativistic hierarchy + ablation audit

To move toward discovery-grade standards, we added an explicit one-electron relativistic hierarchy audit (`outputs/relativistic_ablation/`):
- benchmark layers: nonrelativistic Schrödinger, leading Pauli fine structure, and exact Dirac energies,
- fine-splitting benchmark: \(E(2p_{3/2})-E(2p_{1/2})\),
- Dirac-SPS lower-component ablation using a scale parameter.

Current summary (`outputs/relativistic_ablation/summary.json`):
- energy MAE improvement (Pauli over nonrel) across tested \(Z\): minimum factor \(\approx 15.1\),
- Dirac \(2p\) splitting fit (for \(5\le Z\le 30\)): exponent \(4.016\) (near expected \(Z^4\)),
- Pauli-vs-Dirac splitting relative error in same range: max \(3.0\%\),
- small-component ablation: scale\(=0\) gives numerically zero SPS signal; scale\(=1\) exceeds scale\(=0.5\) for all tested \(Z\), with median ratio \(\approx 1.99\) (near-linear response).

All relativistic-ablation gates pass in `outputs/relativistic_ablation/claim_audit.md`.
This is still one-electron and not equivalent to DHF/MBPT/CI many-body validation.

![Relativistic hierarchy energy errors](figs/relativistic_energy_mae_vs_z.png)

![2p fine-structure splitting benchmark](figs/relativistic_2p_split_vs_z.png)

![Dirac-SPS small-component ablation](figs/relativistic_sps_small_component_ablation.png)

### 8.8 Many-body surrogate correction ablation

We added a controlled correction-layer surrogate (`outputs/manybody_surrogate_ablation/`) to emulate a DHF-like baseline plus two ordered correlation layers:
- baseline: shell-resolved independent-particle contribution (DHF-like proxy),
- first correction: RPA-like core-polarization factor,
- second correction: Sigma-like subleading factor.

This is explicitly not a literal DHF/MBPT/CI implementation. The objective is to enforce correction-hierarchy discipline with machine-checkable gates.

Current summary (`outputs/manybody_surrogate_ablation/summary.json`):
- median \(|\Delta_{\mathrm{RPA}}/d_{\mathrm{DHF}}| = 0.134\),
- median \(|\Delta_{\Sigma}/\Delta_{\mathrm{RPA}}| = 0.053\),
- shell sign stability fraction \(=1.0\),
- shell layer monotonicity fraction \(=1.0\),
- max \(\sigma\)-layer spread across \(n_{\max}\in\{8,10,12\}\): \(1.76\%\).

All many-body-surrogate gates pass in
`outputs/manybody_surrogate_ablation/claim_audit.md`.
This improves robustness discipline while remaining explicit about surrogate scope.

![Many-body surrogate layer magnitudes](figs/manybody_surrogate_layers_vs_z.png)

![Many-body surrogate relative increments](figs/manybody_surrogate_relative_increments.png)

### 8.9 Blind synthetic inference audit

To test parameter-recovery discipline, we added a blind synthetic inference workflow
(`outputs/inference_blind_audit/`) that:
- builds a multi-observable design matrix from the current surrogate-enhanced pipeline,
- generates noisy pseudo-measurements from hidden couplings,
- recovers the coupling with weighted linear inference and uncertainty propagation,
- evaluates coverage, pull consistency, sign recovery, and SNR.

Current summary (`outputs/inference_blind_audit/summary.json`):
- median relative coupling error: \(0.171\),
- 68% interval coverage: \(0.67\),
- pull standard deviation: \(1.06\),
- sign accuracy: \(0.915\),
- median SNR: \(3.36\).

All blind-inference gates pass in `outputs/inference_blind_audit/claim_audit.md`.
This validates inference mechanics on synthetic data; it does not yet represent full experimental-systematics inference.

![Blind inference true-vs-estimated coupling](figs/inference_blind_true_vs_est.png)

![Blind inference pull histogram](figs/inference_blind_pull_hist.png)

### 8.10 Effective-radius collapse audit

To formalize the profile-family interpretation, we added
`outputs/effective_radius_collapse/`, which compares Gaussian and Yukawa
breakdown boundaries in two regimes:
- equal numeric \(\sigma\) pairing,
- RMS-radius-matched pairing (\(\sigma_Y=\sigma_G/\sqrt{8}\)).

For each paired point we compute
\[
\Delta_{\mathrm{profile}} = \left|\log_{10}\frac{g_{\mathrm{break}}^{(Y)}}{g_{\mathrm{break}}^{(G)}}\right|.
\]
Current summary (`outputs/effective_radius_collapse/summary.json`):
- equal-\(\sigma\) mean mismatch: \(0.411\),
- RMS-matched mean mismatch: \(0.067\),
- mismatch reduction factor: \(6.17\times\),
- RMS-matched \(p90\) mismatch: \(0.138\).

All collapse gates pass in `outputs/effective_radius_collapse/claim_audit.md`.
This strengthens the interpretation that cross-profile differences in this toy setup
are dominated by effective short-range radius definitions rather than profile labels.

![Effective-radius collapse mismatch distributions](figs/effective_radius_collapse_mismatch.png)

![Cross-profile ratio by Z](figs/effective_radius_collapse_ratio_by_z.png)

### 8.11 Dirac-SPS local-exponent crossover audit

To probe whether relativistic structure changes scaling behavior (beyond a single global fit),
we ran a dedicated transition scan in the Dirac-SPS pilot model:
- \(Z=\{10,12,\dots,30\}\), \(n_{\max}=\{4,5,6\}\), \(\sigma=\{0.08,0.12,0.20,0.35\}\),
- coupling range \(C_S \in [10^{-9},10^{0.5}]\),
- local fits on sliding \(Z\)-windows (size \(4\)).

For each window and threshold, we fit
\[
c_{\mathrm{break}} \propto Z^{a_{\mathrm{local}}}\sigma^{b_{\mathrm{local}}}n_{\max}^{c_{\mathrm{local}}},
\]
and track confidence intervals on \(a_{\mathrm{local}}\).

Current audited result (`outputs/dirac_sps_crossover_claim/summary.json`):
- at thresholds \(10^{-5}\) and \(3\times10^{-5}\), low-\(Z\) windows have \(a_{\mathrm{local}}<0\) with CI entirely below zero,
- higher-\(Z\) windows have \(a_{\mathrm{local}}>0\) with CI entirely above zero,
- ordered sign transition is detected with a finite transition band around \(Z\in(16,22)\),
- all crossover gates pass in `outputs/dirac_sps_crossover_claim/claim_audit.md`.

Interpretation (scoped): in this one-electron Dirac-SPS pilot, breakdown-scaling with \(Z\) shows a
local sign flip between low and higher \(Z\), consistent with a relativistic crossover in the control
parameter structure. This is candidate physics structure, not yet a full many-body discovery claim.

![Dirac-SPS local exponent crossover](figs/dirac_sps_transition_sliding.png)

### 8.12 Literature-overlap screen

A preliminary overlap matrix is provided in:
- `paper/literature_overlap_matrix.md`

Current interpretation from that screen:
- strong overlap in broad EDM/Schiff context,
- plausible non-overlap in this specific toy-method falsification workflow,
- insufficient by itself for a high-confidence novelty proof.

## Appendix A: Repository Map
- `hydrogen_edm/hydrogen_edm/basis_nonrel.py`: \(|nlm\rangle\) basis builder.
- `hydrogen_edm/hydrogen_edm/radial.py`: analytic radial functions + cached integrals.
- `hydrogen_edm/hydrogen_edm/operators.py`: \(z\), Stark, and toy CP/T operator matrices.
- `hydrogen_edm/hydrogen_edm/hamiltonian.py`: \(H_0+H_{Stark}+H_{PT}\) assembly.
- `hydrogen_edm/hydrogen_edm/solver.py`: perturbative helpers + diagonalization.
- `hydrogen_edm/hydrogen_edm/observables.py`: dipoles, polarizability, Stark benchmarks.
- `hydrogen_edm/hydrogen_edm/independent_fd.py`: independent finite-difference radial solver.
- `hydrogen_edm/hydrogen_edm/relativistic_models.py`: one-electron relativistic hierarchy formulas.
- `hydrogen_edm/hydrogen_edm/manybody_surrogate.py`: surrogate correlation-layer model.
- `hydrogen_edm/hydrogen_edm/inference.py`: linear coupling inference helpers.
- `hydrogen_edm/hydrogen_edm/collapse.py`: profile-collapse pairing and mismatch metrics.
- `hydrogen_edm/hydrogen_edm/crossover.py`: local exponent fitting and transition detection helpers.
- `hydrogen_edm/hydrogen_edm/cli.py`: command line entry points.
- `tests/`: benchmark tests.
- `notebooks/`: exploratory demonstrations.
- `scripts/independent_crosscheck.py`: independent FD claim-audit generator.
- `scripts/relativistic_ablation.py`: relativistic hierarchy + ablation claim-audit generator.
- `scripts/manybody_surrogate_ablation.py`: surrogate many-body correction-layer audit.
- `scripts/inference_blind_audit.py`: synthetic blind inference claim-audit generator.
- `scripts/effective_radius_collapse.py`: profile-collapse claim-audit generator.
- `scripts/dirac_sps_crossover.py`: local sign-crossover claim-audit generator.
