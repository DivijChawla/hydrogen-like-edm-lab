# Project 1: Hydrogen EDM Pipeline

Research-grade portfolio artifact for the INTURN 26-2 application.
This repository demonstrates self-learned quantum mechanics practice through matrix elements, perturbation theory, benchmark validation, and reproducible scientific reporting.
It targets EDM/CPV relevance by connecting standard Stark physics to CP/T-odd parity mixing in hydrogen-like systems.

## Goal and Audience

- Goal: an "I can already do this work" artifact for INTURN 26-2, showing QM competence, perturbative matrix-element workflow, validation discipline, and scientific writing.
- Primary audience: INT postdocs/faculty mentors who skim quickly.

## 30-Second Read

- Standard Stark benchmarks are reproduced (credibility check).
- The model is extended to CP/T-odd perturbations in hydrogen-like systems (direct relevance).
- Results converge with basis cutoff and regenerate from one command (research maturity).

## Why This Matters for EDM / CPV

Atomic EDM searches are precision tests of CP/T violation beyond the Standard Model.
A credible EDM workflow must show three things: known-physics reproduction, controlled extension to odd operators, and reproducible convergence behavior.
This project is a compact version of that workflow.

## Key Result (Quick Look)

![Key results: Stark benchmark and extracted polarizability](paper/figs/stark_validation.png)

## Reproduce Everything

```bash
make PY=./.venv/bin/python all
```

One command regenerates figures and benchmark artifacts in `/outputs` and `/paper/figs`.

## Novelty-Hunt Audit

Run a stricter analysis pipeline that scans parameter regimes, extracts a perturbative-breakdown boundary, and writes a claim audit:

```bash
make PY=./.venv/bin/python novelty-hunt
```

Outputs:

- `/outputs/novelty_hunt/full_scan.csv`
- `/outputs/novelty_hunt/breakdown_map.csv`
- `/outputs/novelty_hunt/figs/breakdown_heatmap.png`
- `/outputs/novelty_hunt/figs/method_gap_vs_g.png`
- `/outputs/novelty_hunt/figs/exponent_threshold_stability.png`
- `/outputs/novelty_hunt/claim_audit.md`

Run a heavier stress-test suite (multiple scan designs + cross-scan exponent comparison):

```bash
make PY=./.venv/bin/python novelty-stress
```

Additional stress outputs:

- `/outputs/novelty_hunt_focused/`
- `/outputs/novelty_hunt_focused_stable/`
- `/outputs/novelty_hunt_focused_fineg/`
- `/outputs/novelty_hunt_slice/`
- `/outputs/novelty_hunt/scan_comparison.csv`
- `/outputs/novelty_hunt/figs/scan_design_exponent_comparison.png`

Run operator-family robustness checks (same scan grid, different PT profile shapes):

```bash
make PY=./.venv/bin/python novelty-operator-robustness
```

Run the RMS-radius-matched control (normalizes profile size before comparing signs):

```bash
make PY=./.venv/bin/python novelty-operator-rmsmatch-control
```

Build a formal claim/falsification checklist from generated outputs:

```bash
make PY=./.venv/bin/python novelty-dossier
```

Build a one-page claim-vs-non-claim brief plus machine-readable falsification matrix:

```bash
make PY=./.venv/bin/python claim-brief
```

Run the pilot Dirac-SPS scan (semi-relativistic proxy):

```bash
make PY=./.venv/bin/python dirac-sps-pilot
```

Run the Dirac-SPS crossover audit (local exponent sign-flip band):

```bash
make PY=./.venv/bin/python dirac-sps-crossover
```

Run the independent-particle many-electron demo:

```bash
make PY=./.venv/bin/python many-electron-demo
```

Build uncertainty/error budget beyond basis-cutoff checks:

```bash
make PY=./.venv/bin/python uncertainty-budget
```

Run an independent finite-difference physics cross-check (separate radial solver path):

```bash
make PY=./.venv/bin/python independent-crosscheck
```

Run relativistic hierarchy + ablation audit (NR vs Pauli vs Dirac + small-component sensitivity):

```bash
make PY=./.venv/bin/python relativistic-ablation
```

Run many-body surrogate ablation audit (DHF-like -> +RPA-like -> +Sigma-like):

```bash
make PY=./.venv/bin/python manybody-surrogate-ablation
```

Run blind synthetic coupling-inference audit (noisy pseudo-measurements):

```bash
make PY=./.venv/bin/python inference-blind-audit
```

Run effective-radius collapse audit (equal-σ vs RMS-matched cross-profile comparison):

```bash
make PY=./.venv/bin/python effective-radius-collapse
```

Operator-robustness outputs:

- `/outputs/novelty_hunt_gaussian/`
- `/outputs/novelty_hunt_yukawa/`
- `/outputs/novelty_operator_robustness/profile_comparison.csv`
- `/outputs/novelty_operator_robustness/figs/z_exponent_by_profile.png`
- `/outputs/novelty_operator_robustness/claim_audit.md`
- `/outputs/novelty_hunt_yukawa_rmsmatch/`
- `/outputs/novelty_operator_robustness_rmsmatch/profile_comparison.csv`
- `/outputs/novelty_operator_robustness_rmsmatch/figs/z_exponent_by_profile.png`
- `/outputs/novelty_dossier/claim_dossier.md`
- `/outputs/novelty_dossier/summary.json`
- `/outputs/claim_brief/claim_vs_nonclaim.md`
- `/outputs/claim_brief/falsification_matrix.json`
- `/outputs/dirac_sps_novelty/`
- `/outputs/dirac_sps_crossover_transition/`
- `/outputs/dirac_sps_crossover_claim/`
- `/outputs/many_electron_demo/`
- `/outputs/uncertainty_budget/`
- `/outputs/independent_crosscheck/`
- `/outputs/relativistic_ablation/`
- `/outputs/manybody_surrogate_ablation/`
- `/outputs/inference_blind_audit/`
- `/outputs/effective_radius_collapse/`

Current evidence from expanded scans:

- Robust: a nontrivial perturbative-breakdown surface exists and is reproducibly extractable.
- Robust (within profile): extracted boundary is invariant across `n_max = 10, 12, 14` on the default grid.
- Robust (within profile): fitted exponent signs are stable across threshold sweeps.
- Cross-profile nuance: raw equal-`sigma` comparison shows sign flip (`gaussian`: negative, `yukawa`: positive), but RMS-radius-matched control restores aligned negative signs.
- Candidate insight: boundary scaling appears controlled more by effective short-range radius than by profile label alone.
- Relativistic hierarchy audit passes: \(2p\) Dirac splitting scales as \(Z^{4.016}\) (fit range \(Z\le 30\)) and Pauli-vs-Dirac low-\(Z\) split error stays below 5%.
- Many-body surrogate audit passes: median \(|\Delta_{\mathrm{RPA}}/d_{\mathrm{DHF}}|=0.134\), median \(|\Delta_{\Sigma}/\Delta_{\mathrm{RPA}}|=0.053\), shell-sign stability \(=1.0\), basis spread \(<2\%\).
- Blind inference audit passes: median relative coupling error \(=0.171\), 68% interval coverage \(=0.67\), pull std \(=1.06\), median SNR \(=3.36\).
- Effective-radius collapse audit passes: mean \(|\log_{10}(g_Y/g_G)|\) drops from \(0.411\) (equal \(\sigma\)) to \(0.067\) (RMS-matched), a \(6.17\times\) mismatch reduction.
- Dirac-SPS crossover audit passes: local \(Z\)-exponent is negative in low-\(Z\) windows and positive in higher-\(Z\) windows, with a transition band around \(Z\in(16,22)\) for moderate thresholds.
- Not yet robust: a universal profile-independent exponent law.

Scope note for new additions:

- Dirac-SPS path is a pilot semi-relativistic proxy implementation (not a full many-body relativistic EDM code).
- Many-electron path uses an independent-particle shell model (not correlated many-body CI/CC).
- Independent FD cross-check strengthens validation rigor via an alternate discretization path, but is still not a full many-body discovery claim.
- Relativistic ablation audit is one-electron (NR/Pauli/Dirac hierarchy), not yet DHF/MBPT/CI many-body.
- Many-body surrogate ablation enforces correction-layer discipline but remains a surrogate (not literal DHF/MBPT/CI numerics).
- Blind inference audit validates inversion discipline on synthetic data, not on real experimental covariance/systematics.
- Effective-radius collapse audit supports a radius-controlled interpretation inside this toy model only.
- Dirac-SPS crossover audit is one-electron pilot evidence, not a full many-body relativistic discovery claim.
- Novelty dossier records pass/fail gates so claims are auditable.

## Validation Checks

- Selection rules for `z = r cos(theta)` verified numerically: `Δl = ±1`, `Δm = 0` (0 violations).
- `n=2` Stark splitting reproduces degenerate first-order pattern with tiny numerical error.
- Ground-state polarizability check reported as:
  bound-state discrete sum (from truncated basis) versus exact `α(1s)=9/2` including continuum.

## What’s Next

- Finite-size nucleus modeling with explicit sensitivity scans.
- Dirac basis (`|n κ m⟩`) for relativistic matrix elements.
- Improved CP/T-odd operator realism (beyond current toy odd interaction).
- Extension path from hydrogenic atom to molecules and effective-field interpretation.

## Packaging and Non-Negotiables

- License: MIT (`LICENSE`).
- One-click runnable pipeline: `make all`.
- Short PDF report: `/paper/report.pdf`.
- Source report: `/paper/report.md`.
- Pinned release tag: `v0.1.0`.

## Changelog

- Release history: `/CHANGELOG.md`
- Latest entry summarizes the Dirac-SPS pilot, many-electron proxy, uncertainty budget, and novelty dossier additions.
- Claim boundary for reviewers: methods/robustness advance, not a claim of new fundamental-physics discovery.

## Mentor Packet

- Mentor email draft: `/paper/mentor_update_email.md`
- Discovery-track criteria and upgrade plan: `/paper/discovery_track_plan.md`

## Install

### Editable install

```bash
python3 -m pip install -e '.[dev]'
```

### Requirements files

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -r requirements-dev.txt
```

## CLI Examples

```bash
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli basis --n-max 6
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli stark --n-max 14 --e-field 1e-4
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli pt-edm --n-max 12 --g-pt 5e-4 --sigma 0.35
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli pt-edm --n-max 12 --g-pt 5e-4 --sigma 0.35 --pt-profile yukawa
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli scan --n-max-list 8,10,12 --g-pt 5e-4 --sigma 0.35 --pt-profile yukawa --output outputs/tmp_scan.csv
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli dirac-sps --n-max 6 --z 30 --c-s 1e-4 --sigma 0.2
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli many-electron --n-max 8 --z 11 --config sodium_like --g-pt 5e-4 --sigma 0.35
PYTHONPATH=hydrogen_edm python3 scripts/novelty_hunt.py --output-dir outputs/tmp_yukawa_rms --pt-profile yukawa --sigma-reference-profile gaussian --sigma-values 0.06,0.08,0.12,0.20,0.35
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli levels --n-max 8 --e-field 1e-4 --g-pt 5e-4
```

## Repository Structure

- `/hydrogen_edm/hydrogen_edm/`: package source
- `/tests/`: benchmark tests
- `/outputs/`: generated numeric artifacts
- `/paper/report.md`: detailed mini-report
- `/paper/report.pdf`: short PDF report
- `/paper/literature_overlap_matrix.md`: preliminary novelty overlap screen
- `/paper/literature_systematic_screen.md`: systematic inclusion/exclusion screen
- `/paper/figs/`: generated figures
- `/scripts/novelty_hunt.py`: candidate-novelty analysis workflow
- `/docs/`: static GitHub Pages site
- `/.github/workflows/`: CI + Pages deployment
