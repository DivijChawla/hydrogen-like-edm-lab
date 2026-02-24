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

## Appendix A: Repository Map
- `hydrogen_edm/hydrogen_edm/basis_nonrel.py`: \(|nlm\rangle\) basis builder.
- `hydrogen_edm/hydrogen_edm/radial.py`: analytic radial functions + cached integrals.
- `hydrogen_edm/hydrogen_edm/operators.py`: \(z\), Stark, and toy CP/T operator matrices.
- `hydrogen_edm/hydrogen_edm/hamiltonian.py`: \(H_0+H_{Stark}+H_{PT}\) assembly.
- `hydrogen_edm/hydrogen_edm/solver.py`: perturbative helpers + diagonalization.
- `hydrogen_edm/hydrogen_edm/observables.py`: dipoles, polarizability, Stark benchmarks.
- `hydrogen_edm/hydrogen_edm/cli.py`: command line entry points.
- `tests/`: benchmark tests.
- `notebooks/`: exploratory demonstrations.

