#!/usr/bin/env python3
"""Build a reviewer-facing static showcase page in docs/."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_scan(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _copy_figures(src_dir: Path, dst_dir: Path) -> dict[str, bool]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ["stark_validation.png", "pt_convergence.png", "scaling_z_and_coupling.png"]:
        shutil.copy2(src_dir / name, dst_dir / name)
    flags = {"fd": False, "rel": False, "mb": False, "inf": False, "col": False, "xov": False, "phase": False}
    optional = {
        "fd_alpha_cumulative.png": "fd",
        "relativistic_2p_split_vs_z.png": "rel",
        "manybody_surrogate_relative_increments.png": "mb",
        "inference_blind_pull_hist.png": "inf",
        "effective_radius_collapse_mismatch.png": "col",
        "dirac_sps_transition_sliding.png": "xov",
        "dirac_profile_phase_overview.png": "phase",
    }
    for name, key in optional.items():
        path = src_dir / name
        if path.exists():
            shutil.copy2(path, dst_dir / path.name)
            flags[key] = True
    return flags


def build_html(
    validation: dict,
    figures: dict,
    scan_rows: list[dict[str, str]],
    *,
    include_fd: bool,
    include_rel: bool,
    include_mb: bool,
    include_inf: bool,
    include_col: bool,
    include_xov: bool,
    include_phase: bool,
) -> str:
    v = validation
    f = figures["figures"]

    n2_err = v["n2_stark_max_abs_error"]
    alpha_discrete = v["alpha_1s_discrete"]
    alpha_exact = v["alpha_1s_exact"]
    d_pert = f["pt_convergence"]["final_d_pert"]
    d_diag = f["pt_convergence"]["final_d_diag"]
    changelog_url = "https://github.com/DivijChawla/hydrogen-like-edm-lab/blob/main/CHANGELOG.md"

    scan_table_rows = "\n".join(
        f"<tr><td>{r['n_max']}</td><td>{r['edm_perturbative']}</td><td>{r['edm_diagonalized']}</td></tr>"
        for r in scan_rows
    )
    fd_card = ""
    if include_fd:
        fd_card = """
        <div>
          <img src=\"figs/fd_alpha_cumulative.png\" alt=\"Independent FD cross-check\" />
          <p class=\"muted\">Independent finite-difference cross-check: cumulative alpha(1s) recovery.</p>
        </div>
"""
    rel_card = ""
    if include_rel:
        rel_card = """
        <div>
          <img src=\"figs/relativistic_2p_split_vs_z.png\" alt=\"Relativistic splitting benchmark\" />
          <p class=\"muted\">Relativistic benchmark: Dirac 2p fine splitting with Z-scaling fit.</p>
        </div>
"""
    mb_card = ""
    if include_mb:
        mb_card = """
        <div>
          <img src=\"figs/manybody_surrogate_relative_increments.png\" alt=\"Many-body surrogate ablation\" />
          <p class=\"muted\">Many-body surrogate ablation: RPA-like and Sigma-like relative increments.</p>
        </div>
"""
    inf_card = ""
    if include_inf:
        inf_card = """
        <div>
          <img src=\"figs/inference_blind_pull_hist.png\" alt=\"Blind inference pull histogram\" />
          <p class=\"muted\">Blind synthetic inference: pull-distribution consistency check.</p>
        </div>
"""
    col_card = ""
    if include_col:
        col_card = """
        <div>
          <img src=\"figs/effective_radius_collapse_mismatch.png\" alt=\"Effective-radius collapse\" />
          <p class=\"muted\">Effective-radius collapse audit: equal-σ mismatch vs RMS-matched mismatch.</p>
        </div>
"""
    xov_card = ""
    if include_xov:
        xov_card = """
        <div>
          <img src=\"figs/dirac_sps_transition_sliding.png\" alt=\"Dirac-SPS crossover\" />
          <p class=\"muted\">Dirac-SPS local exponent crossover: low-Z negative to higher-Z positive band.</p>
        </div>
"""
    phase_card = ""
    if include_phase:
        phase_card = """
        <div>
          <img src=\"figs/dirac_profile_phase_overview.png\" alt=\"Dirac profile phase audit\" />
          <p class=\"muted\">Upgraded one-electron Dirac profile audit: gaussian vs yukawa phase separation.</p>
        </div>
"""

    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Hydrogen-like EDM Lab</title>
  <style>
    :root {{
      --bg: #f7f7f2;
      --panel: #ffffff;
      --ink: #1c1c1c;
      --muted: #555;
      --accent: #0b6e4f;
      --border: #d7d7cf;
    }}
    body {{
      margin: 0;
      background: linear-gradient(120deg, #f7f7f2, #efefe8);
      color: var(--ink);
      font-family: ui-serif, Georgia, Cambria, "Times New Roman", Times, serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 980px; margin: 0 auto; padding: 24px; }}
    .hero {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
      margin-bottom: 20px;
    }}
    h1, h2 {{ margin: 0 0 10px; }}
    h1 {{ font-size: 2.0rem; }}
    h2 {{ font-size: 1.3rem; margin-top: 18px; }}
    p, li {{ font-size: 1.02rem; }}
    .muted {{ color: var(--muted); }}
    .badge {{
      display: inline-block;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 4px 10px;
      margin-right: 6px;
      font-size: 0.84rem;
      background: #fafaf7;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin: 16px 0;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
    }}
    img {{
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #fff;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.95rem; }}
    th, td {{ border: 1px solid var(--border); padding: 7px; text-align: left; }}
    th {{ background: #f3f3ee; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{ background: #f1f1ea; padding: 1px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class=\"wrap\">
    <section class=\"hero\">
      <div class=\"badge\">Hydrogen-like EDM Lab</div>
      <div class=\"badge\">QM + perturbation theory</div>
      <div class=\"badge\">Reproducible pipeline</div>
      <h1>From Stark Benchmarks to CP/T-odd Toy Signals</h1>
      <p>
        This project builds a non-relativistic hydrogenic computation pipeline that first reproduces known Stark-effect physics,
        then adds a controlled odd-parity toy operator to study induced EDM-like signals.
      </p>
      <p class=\"muted\">Last updated: {updated}</p>
    </section>

    <section class=\"panel\">
      <h2>What Was Validated</h2>
      <ul>
        <li><strong>Selection rules:</strong> \u0394l=\u00b11, \u0394m=0 for <code>z=r cos\u03b8</code> couplings (violations: <strong>{v['selection_rule_violations']}</strong>).</li>
        <li><strong>n=2 Stark splitting:</strong> numerical vs analytic max error = <strong>{n2_err:.3e}</strong>.</li>
        <li><strong>Polarizability sanity:</strong> bound-state sum \u03b1(1s)=<strong>{alpha_discrete:.6f}</strong> vs exact (bound+continuum) <strong>{alpha_exact:.6f}</strong>.</li>
        <li><strong>CP/T-odd toy EDM convergence:</strong> perturbative <strong>{d_pert}</strong>, diagonalized <strong>{d_diag}</strong>.</li>
      </ul>
    </section>

    <section class=\"panel\">
      <h2>Key Figures</h2>
      <div class=\"grid\">
        <div>
          <img src=\"figs/stark_validation.png\" alt=\"Stark validation\" />
          <p class=\"muted\">Stark validation: n=2 splitting and 1s polarizability fit.</p>
        </div>
        <div>
          <img src=\"figs/pt_convergence.png\" alt=\"PT convergence\" />
          <p class=\"muted\">CP/T-odd toy signal convergence vs basis cutoff.</p>
        </div>
        <div>
          <img src=\"figs/scaling_z_and_coupling.png\" alt=\"Scaling\" />
          <p class=\"muted\">Signal scaling with Z and coupling parameter.</p>
        </div>
{fd_card}
{rel_card}
{mb_card}
{inf_card}
{col_card}
{xov_card}
{phase_card}
      </div>
    </section>

    <section class=\"panel\">
      <h2>Recent Research Updates (v0.2.0)</h2>
      <ul>
        <li>Added one-electron Dirac-SPS scans with explicit Dirac-Coulomb radial spinors and finite-size nucleus profiles.</li>
        <li>Added independent-particle many-electron demo to test shell-occupancy aggregation behavior.</li>
        <li>Added profile-family controls with RMS-radius matching and a claim-audit dossier.</li>
        <li>Added uncertainty budget decomposition beyond basis cutoff (method gap, quadrature, profile sensitivity).</li>
        <li>Added an independent finite-difference radial cross-check to verify key observables via a separate solver path.</li>
        <li>Added a relativistic hierarchy/ablation audit (NR vs Pauli vs Dirac, plus small-component sensitivity checks).</li>
        <li>Added a many-body surrogate layer audit (DHF-like baseline with RPA-like and Sigma-like correction ablations).</li>
        <li>Added a blind synthetic coupling-inference audit with coverage/pull/SNR gates.</li>
        <li>Added an effective-radius collapse audit to quantify profile-family alignment after RMS-size matching.</li>
        <li>Added a Dirac-SPS local-exponent crossover audit to localize a sign-flip transition band in Z.</li>
        <li>Added Dirac cross-profile phase audits (equal-parameter and RMS-matched controls) to separate profile-shape effects from effective-size effects.</li>
      </ul>
      <p>
        Full release notes: <a href=\"{changelog_url}\">CHANGELOG.md</a>.
      </p>
      <p class=\"muted\">
        Claim boundary: this is a validated methods and robustness contribution, not a claim of new fundamental-physics discovery.
      </p>
    </section>

    <section class=\"panel\">
      <h2>Convergence Table (EDM proxy)</h2>
      <table>
        <thead>
          <tr><th>n_max</th><th>perturbative</th><th>diagonalized</th></tr>
        </thead>
        <tbody>
          {scan_table_rows}
        </tbody>
      </table>
    </section>

    <section class=\"panel\">
      <h2>Repository Guide</h2>
      <ul>
        <li>Code package: <code>hydrogen_edm/hydrogen_edm/</code></li>
        <li>Validation tests: <code>tests/</code></li>
        <li>Mini-paper: <code>paper/report.md</code></li>
        <li>Repro command: <code>make all</code></li>
      </ul>
      <p>
        For reviewers: this is a toy-model methodology pipeline, not yet a full relativistic many-body EDM analysis.
      </p>
    </section>
  </div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--docs-dir", default="docs")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    docs = (root / args.docs_dir).resolve()
    docs.mkdir(parents=True, exist_ok=True)

    validation = _read_json(root / "outputs" / "validation.json")
    figures = _read_json(root / "outputs" / "figures.json")
    scan_rows = _read_scan(root / "outputs" / "pt_basis_scan.csv")

    copied = _copy_figures(root / "paper" / "figs", docs / "figs")
    html = build_html(
        validation,
        figures,
        scan_rows,
        include_fd=copied["fd"],
        include_rel=copied["rel"],
        include_mb=copied["mb"],
        include_inf=copied["inf"],
        include_col=copied["col"],
        include_xov=copied["xov"],
        include_phase=copied["phase"],
    )
    (docs / "index.html").write_text(html, encoding="utf-8")

    print(f"Wrote {docs / 'index.html'}")


if __name__ == "__main__":
    main()
