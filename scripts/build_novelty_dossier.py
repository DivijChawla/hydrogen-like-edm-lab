#!/usr/bin/env python3
"""Build a claim/falsification dossier for novelty experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class GateResult:
    name: str
    passed: bool
    value: str
    criterion: str


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sign_stats(robust_path: Path, prefix: str) -> tuple[float, float, float]:
    df = pd.read_csv(robust_path)
    lo = df[f"{prefix}_lo"].to_numpy(dtype=float)
    hi = df[f"{prefix}_hi"].to_numpy(dtype=float)
    mask = pd.notna(lo) & pd.notna(hi)
    if mask.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    neg = float((hi[mask] < 0.0).mean())
    pos = float((lo[mask] > 0.0).mean())
    return neg, pos, float(max(neg, pos))


def _exp_from_summary(summary_path: Path, key: str) -> tuple[float, float, float]:
    s = _load_json(summary_path)
    fit = s["breakdown_fit"]
    return float(fit[key]), float(fit[f"{key}_lo"]), float(fit[f"{key}_hi"])


def _fmt_bool(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _gate_table_md(gates: list[GateResult]) -> str:
    lines = [
        "| Gate | Status | Value | Criterion |",
        "|---|---|---|---|",
    ]
    for g in gates:
        lines.append(f"| {g.name} | {_fmt_bool(g.passed)} | {g.value} | {g.criterion} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-dir", default="outputs/novelty_dossier")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = (root / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    validation = _load_json(root / "outputs" / "validation.json")
    gaussian_summary = root / "outputs" / "novelty_hunt_gaussian" / "summary.json"
    gaussian_robust = root / "outputs" / "novelty_hunt_gaussian" / "threshold_robustness.csv"
    yukawa_summary = root / "outputs" / "novelty_hunt_yukawa" / "summary.json"
    yukawa_robust = root / "outputs" / "novelty_hunt_yukawa" / "threshold_robustness.csv"
    rms_summary = root / "outputs" / "novelty_hunt_yukawa_rmsmatch" / "summary.json"
    rms_robust = root / "outputs" / "novelty_hunt_yukawa_rmsmatch" / "threshold_robustness.csv"
    fd_crosscheck = root / "outputs" / "independent_crosscheck" / "summary.json"
    rel_ablation = root / "outputs" / "relativistic_ablation" / "summary.json"
    manybody_surrogate = root / "outputs" / "manybody_surrogate_ablation" / "summary.json"
    collapse_summary = root / "outputs" / "effective_radius_collapse" / "summary.json"
    dirac_crossover = root / "outputs" / "dirac_sps_crossover_claim" / "summary.json"
    inference_blind = root / "outputs" / "inference_blind_audit" / "summary.json"

    g_exp_z, g_exp_z_lo, g_exp_z_hi = _exp_from_summary(gaussian_summary, "exp_Z")
    y_exp_z, y_exp_z_lo, y_exp_z_hi = _exp_from_summary(yukawa_summary, "exp_Z")
    r_exp_z, r_exp_z_lo, r_exp_z_hi = _exp_from_summary(rms_summary, "exp_Z")
    g_exp_s, _, _ = _exp_from_summary(gaussian_summary, "exp_sigma")
    r_exp_s, _, _ = _exp_from_summary(rms_summary, "exp_sigma")

    g_neg, g_pos, g_cons = _sign_stats(gaussian_robust, "exp_Z")
    y_neg, y_pos, y_cons = _sign_stats(yukawa_robust, "exp_Z")
    r_neg, r_pos, r_cons = _sign_stats(rms_robust, "exp_Z")

    gs = _load_json(gaussian_summary)
    max_basis_ratio = float(gs["basis_invariance"]["max_ratio_max_min"])
    fd = _load_json(fd_crosscheck)
    fd_all_pass = bool(fd.get("all_gates_pass", False))
    fd_alpha_total = float(fd["gates"]["alpha_total_rel_err"]["value"])
    fd_dipole = float(fd["gates"]["z_1s2p_rel_err"]["value"])
    rel = _load_json(rel_ablation)
    rel_all_pass = bool(rel.get("all_gates_pass", False))
    rel_exp = float(rel["fine_splitting_summary"]["dirac_exponent_lowZ"])
    rel_pauli = float(rel["fine_splitting_summary"]["max_pauli_rel_err_lowZ"])
    mb = _load_json(manybody_surrogate)
    mb_all_pass = bool(mb.get("all_gates_pass", False))
    mb_rpa = float(mb["metrics"]["median_rel_rpa_vs_dhf"])
    mb_sigma = float(mb["metrics"]["median_rel_sigma_vs_rpa"])
    coll = _load_json(collapse_summary)
    coll_all_pass = bool(coll.get("all_gates_pass", False))
    coll_raw = float(coll["raw_stats"]["mean_abs_log10_ratio"])
    coll_rms = float(coll["rms_matched_stats"]["mean_abs_log10_ratio"])
    coll_gain = float(coll["improvement_factor_mean_abs_log10"])
    dc = _load_json(dirac_crossover)
    dc_all_pass = bool(dc.get("all_gates_pass", False))
    dc_band = float(dc["transition_band"]["band_width"])
    dc_lo = float(dc["transition_band"]["z_neg_max"])
    dc_hi = float(dc["transition_band"]["z_pos_min"])
    inf = _load_json(inference_blind)
    inf_all_pass = bool(inf.get("all_gates_pass", False))
    inf_cov = float(inf["metrics"]["coverage_68"])
    inf_rel = float(inf["metrics"]["median_relative_error"])

    gates = [
        GateResult(
            "Baseline: selection rules",
            int(validation["selection_rule_violations"]) == 0,
            f"violations={int(validation['selection_rule_violations'])}",
            "must equal 0",
        ),
        GateResult(
            "Baseline: n=2 Stark benchmark",
            float(validation["n2_stark_max_abs_error"]) < 1e-6,
            f"max_err={float(validation['n2_stark_max_abs_error']):.2e}",
            "< 1e-6",
        ),
        GateResult(
            "Gaussian: basis invariance",
            max_basis_ratio <= 1.05,
            f"max_ratio={max_basis_ratio:.3f}",
            "<= 1.05",
        ),
        GateResult(
            "Gaussian: Z sign consistency",
            g_cons >= 0.99 and g_neg >= 0.99,
            f"neg={g_neg:.2f}, pos={g_pos:.2f}",
            "neg ~= 1.0",
        ),
        GateResult(
            "Raw cross-profile sign inversion",
            (g_exp_z_hi < 0.0) and (y_exp_z_lo > 0.0) and (g_cons >= 0.99) and (y_cons >= 0.99),
            f"gauss_hi={g_exp_z_hi:.3f}, yuk_lo={y_exp_z_lo:.3f}, y_pos={y_pos:.2f}",
            "gaussian<0 and yukawa>0 with stable signs",
        ),
        GateResult(
            "RMS-matched cross-profile alignment",
            (g_exp_z_hi < 0.0) and (r_exp_z_hi < 0.0) and (g_cons >= 0.99) and (r_cons >= 0.99),
            f"gauss_hi={g_exp_z_hi:.3f}, rms_hi={r_exp_z_hi:.3f}, rms_neg={r_neg:.2f}",
            "both profiles <0 after RMS matching",
        ),
        GateResult(
            "RMS-matched exponent proximity",
            abs(r_exp_z - g_exp_z) < 0.10 and abs(r_exp_s - g_exp_s) < 0.10,
            f"delta_Z={r_exp_z - g_exp_z:+.3f}, delta_sigma={r_exp_s - g_exp_s:+.3f}",
            "|delta| < 0.10 for Z and sigma",
        ),
        GateResult(
            "Independent FD physics cross-check",
            fd_all_pass,
            f"z_rel={fd_dipole:.2e}, alpha_total_rel={fd_alpha_total:.2e}",
            "all independent FD gates must PASS",
        ),
        GateResult(
            "Relativistic hierarchy + ablation audit",
            rel_all_pass,
            f"split_exp={rel_exp:.3f}, pauli_rel={rel_pauli:.2e}",
            "all relativistic ablation gates must PASS",
        ),
        GateResult(
            "Many-body surrogate ablation audit",
            mb_all_pass,
            f"rpa_rel={mb_rpa:.2e}, sigma_rel={mb_sigma:.2e}",
            "all surrogate many-body gates must PASS",
        ),
        GateResult(
            "Effective-radius collapse audit",
            coll_all_pass,
            f"raw={coll_raw:.2e}, rms={coll_rms:.2e}, gain={coll_gain:.2f}",
            "all effective-radius collapse gates must PASS",
        ),
        GateResult(
            "Dirac-SPS crossover audit",
            dc_all_pass,
            f"Z band=({dc_lo:.1f},{dc_hi:.1f}), width={dc_band:.1f}",
            "all Dirac-SPS crossover gates must PASS",
        ),
        GateResult(
            "Blind synthetic inference audit",
            inf_all_pass,
            f"cov68={inf_cov:.2f}, med_rel={inf_rel:.2e}",
            "all blind-inference gates must PASS",
        ),
    ]

    all_pass = all(g.passed for g in gates)
    if all_pass:
        recommended_claim = (
            "Supported toy-model claim: breakdown-boundary scaling is robust and controlled primarily "
            "by effective short-range radius, and a Dirac-SPS local Z-exponent sign crossover appears in a "
            "finite transition band (around Z~16-22); equal-numeric-sigma profile inversion is a parametrization artifact."
        )
    else:
        recommended_claim = "Do not promote a strong novelty claim yet; at least one falsification gate failed."

    summary = {
        "all_gates_pass": all_pass,
        "recommended_claim": recommended_claim,
        "gates": [g.__dict__ for g in gates],
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Novelty Claim Dossier",
        "",
        "This file tracks explicit pass/fail gates for a defensible claim.",
        "",
        _gate_table_md(gates),
        "",
        "## Recommended Claim",
        f"- {recommended_claim}",
        "",
        "## Notes",
        "- A PASS here supports claim quality inside the toy-model scope only.",
        "- This does not replace literature non-overlap review or realistic EDM operator validation.",
        "- Independent FD gate verifies core observables with a separate radial discretization path.",
        "- Relativistic ablation gate verifies one-electron hierarchy and lower-component sensitivity.",
        "- Many-body surrogate gate verifies correction-layer hierarchy discipline (DHF-like/RPA-like/Sigma-like).",
        "- Effective-radius collapse gate tests whether cross-profile differences collapse after RMS-size matching.",
        "- Dirac-SPS crossover gate tests local sign-flip transition in Z-scaling across a finite transition band.",
        "- Blind inference gate verifies coupling-recovery discipline on synthetic noisy measurements.",
    ]
    (out_dir / "claim_dossier.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "dossier": str(out_dir / "claim_dossier.md")}, indent=2))


if __name__ == "__main__":
    main()
