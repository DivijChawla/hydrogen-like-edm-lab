#!/usr/bin/env python3
"""Blind synthetic inference audit for CP/T coupling recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.inference import interval_68, weighted_linear_coupling_estimate
from hydrogen_edm.many_electron import build_configuration, many_electron_edm_perturbative
from hydrogen_edm.manybody_surrogate import SurrogateCorrelationModel, apply_surrogate_layers


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _parse_str_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/inference_blind_audit")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--n-trials", type=int, default=400)
    p.add_argument("--z-values", default="11,19,37,55")
    p.add_argument("--configs", default="hydrogen_1s,neon_like,sodium_like")
    p.add_argument("--n-max", type=int, default=10)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--pt-profile", default="gaussian", choices=["gaussian", "yukawa"])
    p.add_argument("--g-reference", type=float, default=5e-4)
    p.add_argument("--g-min-log10", type=float, default=-6.2)
    p.add_argument("--g-max-log10", type=float, default=-4.2)
    p.add_argument("--noise-frac", type=float, default=0.06)
    p.add_argument("--noise-floor-frac", type=float, default=0.015)
    return p


def _build_sensitivities(
    *,
    z_values: list[int],
    configs: list[str],
    n_max: int,
    sigma: float,
    pt_profile: str,
    g_reference: float,
    model: SurrogateCorrelationModel,
) -> pd.DataFrame:
    rows = []
    for z in z_values:
        basis = build_nlm_basis(n_max=n_max, z_nuc=z)
        for cfg_name in configs:
            cfg = build_configuration(cfg_name)
            _, shell_dhf = many_electron_edm_perturbative(
                basis,
                config=cfg,
                g_pt=g_reference,
                sigma=sigma,
                pt_profile=pt_profile,
            )
            layered = apply_surrogate_layers(
                shell_contributions_dhf=shell_dhf,
                config=cfg,
                z_nuc=float(z),
                model=model,
            )
            rows.append(
                {
                    "Z": z,
                    "config": cfg_name,
                    "d_sigma_layer_ref": layered.d_sigma,
                    "sensitivity": layered.d_sigma / g_reference,
                }
            )
    df = pd.DataFrame(rows)
    return df[np.isfinite(df["sensitivity"]) & (np.abs(df["sensitivity"]) > 0.0)].reset_index(drop=True)


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    model = SurrogateCorrelationModel()
    z_values = _parse_int_list(args.z_values)
    configs = _parse_str_list(args.configs)

    design = _build_sensitivities(
        z_values=z_values,
        configs=configs,
        n_max=args.n_max,
        sigma=args.sigma,
        pt_profile=args.pt_profile,
        g_reference=args.g_reference,
        model=model,
    )
    design.to_csv(out_dir / "design_sensitivities.csv", index=False)

    k = design["sensitivity"].to_numpy(float)
    y_floor = args.noise_floor_frac * np.abs(k * args.g_reference)

    trial_rows = []
    for t in range(args.n_trials):
        sign = -1.0 if (t % 2 == 0) else 1.0
        g_true = sign * float(10 ** rng.uniform(args.g_min_log10, args.g_max_log10))
        y_true = k * g_true
        sigma_i = np.sqrt((args.noise_frac * np.abs(y_true)) ** 2 + y_floor**2)
        y_obs = y_true + rng.normal(0.0, sigma_i, size=y_true.shape)

        est = weighted_linear_coupling_estimate(k, y_obs, sigma_i)
        lo, hi = interval_68(est)
        covered_68 = bool(lo <= g_true <= hi)
        sign_ok = bool(np.sign(est.g_hat) == np.sign(g_true))
        rel_err = abs(est.g_hat - g_true) / max(abs(g_true), 1e-30)
        pull = (est.g_hat - g_true) / est.sigma
        snr = abs(est.g_hat) / est.sigma
        trial_rows.append(
            {
                "trial": t,
                "g_true": g_true,
                "g_hat": est.g_hat,
                "g_sigma": est.sigma,
                "g_lo68": lo,
                "g_hi68": hi,
                "covered_68": covered_68,
                "sign_correct": sign_ok,
                "rel_error": rel_err,
                "pull": pull,
                "snr": snr,
                "chi2_ndof": est.chi2 / max(est.ndof, 1),
            }
        )

    tdf = pd.DataFrame(trial_rows)
    tdf.to_csv(out_dir / "trial_results.csv", index=False)

    median_rel_err = float(tdf["rel_error"].median())
    coverage_68 = float(tdf["covered_68"].mean())
    sign_acc = float(tdf["sign_correct"].mean())
    pull_std = float(tdf["pull"].std(ddof=1))
    median_snr = float(tdf["snr"].median())
    median_chi2_ndof = float(tdf["chi2_ndof"].median())

    gates = {
        "median_relative_error": {
            "value": median_rel_err,
            "criterion": "< 0.20",
            "pass": median_rel_err < 0.20,
        },
        "coverage_68_window": {
            "value": coverage_68,
            "criterion": "between 0.55 and 0.80",
            "pass": 0.55 <= coverage_68 <= 0.80,
        },
        "pull_std_consistency": {
            "value": pull_std,
            "criterion": "between 0.75 and 1.25",
            "pass": 0.75 <= pull_std <= 1.25,
        },
        "sign_accuracy": {
            "value": sign_acc,
            "criterion": "> 0.90",
            "pass": sign_acc > 0.90,
        },
        "median_snr": {
            "value": median_snr,
            "criterion": "> 3.0",
            "pass": median_snr > 3.0,
        },
    }
    all_pass = all(g["pass"] for g in gates.values())

    # Figures
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.scatter(tdf["g_true"], tdf["g_hat"], s=14, alpha=0.6)
    lim = max(np.max(np.abs(tdf["g_true"])), np.max(np.abs(tdf["g_hat"]))) * 1.08
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("true coupling")
    ax.set_ylabel("estimated coupling")
    ax.set_title("Blind synthetic inference: true vs estimated coupling")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p_scatter = fig_dir / "inference_blind_true_vs_est.png"
    fig.savefig(p_scatter, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.hist(tdf["pull"], bins=36, alpha=0.8, edgecolor="none")
    ax.axvline(0.0, color="k", ls="--", lw=1)
    ax.set_xlabel("(g_hat - g_true) / sigma_g")
    ax.set_ylabel("count")
    ax.set_title("Blind synthetic inference pull distribution")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p_pull = fig_dir / "inference_blind_pull_hist.png"
    fig.savefig(p_pull, dpi=220)
    plt.close(fig)

    blind_payload = {
        "seed": args.seed,
        "n_trials": args.n_trials,
        "g_min_log10": args.g_min_log10,
        "g_max_log10": args.g_max_log10,
        "noise_frac": args.noise_frac,
        "noise_floor_frac": args.noise_floor_frac,
        "design_rows": int(len(design)),
    }
    blind_token = hashlib.sha256(json.dumps(blind_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    summary = {
        "config": {
            "z_values": z_values,
            "configs": configs,
            "n_max": args.n_max,
            "sigma": args.sigma,
            "pt_profile": args.pt_profile,
            "g_reference": args.g_reference,
            "g_min_log10": args.g_min_log10,
            "g_max_log10": args.g_max_log10,
            "noise_frac": args.noise_frac,
            "noise_floor_frac": args.noise_floor_frac,
            "n_trials": args.n_trials,
            "seed": args.seed,
        },
        "blind_token": blind_token,
        "metrics": {
            "median_relative_error": median_rel_err,
            "coverage_68": coverage_68,
            "pull_std": pull_std,
            "sign_accuracy": sign_acc,
            "median_snr": median_snr,
            "median_chi2_ndof": median_chi2_ndof,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "design": str(out_dir / "design_sensitivities.csv"),
            "trials": str(out_dir / "trial_results.csv"),
            "fig_true_vs_est": str(p_scatter),
            "fig_pull_hist": str(p_pull),
        },
        "note": "synthetic-blind inference audit; validates parameter-recovery discipline on generated data",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Blind Synthetic Inference Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        f"- blind token: `{blind_token}`",
        "",
        "## Gates",
    ]
    for kname, gv in gates.items():
        md_lines.append(f"- `{kname}`: {'PASS' if gv['pass'] else 'FAIL'} (value={float(gv['value']):.6e}; {gv['criterion']})")
    md_lines.extend(
        [
            "",
            "## Scope note",
            "- This validates inversion discipline on synthetic data generated from this pipeline.",
            "- It does not replace inference on real experimental data with full systematic covariance.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
