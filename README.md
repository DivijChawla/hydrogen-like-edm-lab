# Hydrogen-like EDM Lab

End-to-end mini-theory pipeline for hydrogen-like atoms:

1. Stark-effect validation in a truncated non-relativistic `|n l m>` basis.
2. Toy CP/T-odd parity-mixing operator and induced atomic EDM proxy.
3. Reproducible figures, tests, notebooks, and mini-paper.

## Install

```bash
python3 -m pip install -e '.[dev]'
```

If `pytest` is unavailable in your environment, you can still run deterministic validations via `make validations`.

## Quickstart

```bash
make all
```

This regenerates:

- `paper/figs/*.png`
- `outputs/validation.json`
- `outputs/pt_basis_scan.csv`

## CLI

Run with `PYTHONPATH=hydrogen_edm` in-place, or install first.

```bash
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli basis --n-max 6
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli stark --n-max 14 --e-field 1e-4
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli pt-edm --n-max 12 --g-pt 5e-4 --sigma 0.35
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm levels --n-max 8 --e-field 1e-4 --g-pt 5e-4
PYTHONPATH=hydrogen_edm python3 -m hydrogen_edm.cli make-figures --output-dir paper/figs
```

## Publish + Showcase

### 1) Build reviewer-facing static site locally

```bash
make PY=./.venv/bin/python pages
```

This generates a deployable site at:

- `docs/index.html`
- `docs/figs/*.png`

### 2) Push to GitHub

```bash
git add .
git commit -m "Add reproducible hydrogen-like EDM pipeline + docs site"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

### 3) Enable GitHub Pages

- Repository Settings -> Pages -> Source: `GitHub Actions`.
- The workflow `.github/workflows/pages.yml` deploys `docs/` automatically on push.

### 4) What to share with reviewers

- GitHub repo URL (full code + tests + report)
- GitHub Pages URL (clean high-level explanation with figures)
- A short note with limitations: toy CP/T-odd operator, non-relativistic one-electron model

## Troubleshooting

- If `zsh` reports `no matches found: .[dev]`, quote extras: `'.[dev]'`.
- If your shell aliases `python3` to a global interpreter, use explicit venv python:
  `make PY=./.venv/bin/python all`

## Physics model summary

- `H0`: hydrogenic non-relativistic energies `E_n = -Z^2/(2 n^2)` (atomic units).
- `H_Stark = -E z` with `z = r cos(theta)`.
- Toy CP/T-odd interaction:
  `H_PT = g_PT * rho_sigma(r) * z`, with
  `rho_sigma(r) = exp[-(r/sigma)^2] / (pi^(3/2) sigma^3)`.

This toy odd operator is pedagogical and not a full EFT operator basis.

## Structure

- `hydrogen_edm/hydrogen_edm/`: package source
- `tests/`: benchmark tests
- `notebooks/`: runnable demos
- `paper/report.md`: mini-paper
- `paper/figs/`: generated figures
- `docs/`: static showcase site for GitHub Pages
- `.github/workflows/`: CI + Pages deployment
