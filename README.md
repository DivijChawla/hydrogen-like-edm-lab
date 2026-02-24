# Project 1: Hydrogen EDM Pipeline

Research-grade portfolio artifact for the INTURN 26-2 application.
This repository demonstrates self-learned quantum mechanics practice through matrix elements, perturbation theory, benchmark validation, and reproducible scientific reporting.
It targets EDM/CPV relevance by connecting standard Stark physics to CP/T-odd parity mixing in hydrogen-like systems.

## Goal and Audience

- Goal: an \"I can already do this work\" artifact for INTURN 26-2, showing QM competence, perturbative matrix-element workflow, validation discipline, and scientific writing.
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
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm levels --n-max 8 --e-field 1e-4 --g-pt 5e-4
```

## Repository Structure

- `/hydrogen_edm/hydrogen_edm/`: package source
- `/tests/`: benchmark tests
- `/outputs/`: generated numeric artifacts
- `/paper/report.md`: detailed mini-report
- `/paper/report.pdf`: short PDF report
- `/paper/figs/`: generated figures
- `/docs/`: static GitHub Pages site
- `/.github/workflows/`: CI + Pages deployment
