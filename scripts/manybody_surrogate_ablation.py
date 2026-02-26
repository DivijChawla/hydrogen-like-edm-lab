#!/usr/bin/env python3
"""Many-body surrogate ablation audit (DHF-like -> +RPA-like -> +Sigma-like)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.many_electron import build_configuration, many_electron_edm_perturbative
from hydrogen_edm.manybody_surrogate import (
    SurrogateCorrelationModel,
    apply_surrogate_layers,
)


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_str_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/manybody_surrogate_ablation")
    p.add_argument("--z-values", default="11,19,37,55")
    p.add_argument("--nmax-values", default="8,10,12")
    p.add_argument("--configs", default="hydrogen_1s,neon_like,sodium_like")
    p.add_argument("--g-pt", type=float, default=5e-4)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--pt-profile", default="gaussian", choices=["gaussian", "yukawa"])
    p.add_argument("--rpa-strength", type=float, default=2.4)
    p.add_argument("--sigma-strength", type=float, default=1.2)
    p.add_argument("--s-wave-boost", type=float, default=0.25)
    p.add_argument("--p-wave-boost", type=float, default=0.10)
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    z_values = _parse_int_list(args.z_values)
    nmax_values = _parse_int_list(args.nmax_values)
    configs = _parse_str_list(args.configs)
    model = SurrogateCorrelationModel(
        rpa_strength=args.rpa_strength,
        sigma_strength=args.sigma_strength,
        s_wave_boost=args.s_wave_boost,
        p_wave_boost=args.p_wave_boost,
    )

    rows = []
    shell_rows = []
    for nmax in nmax_values:
        for z in z_values:
            basis = build_nlm_basis(n_max=nmax, z_nuc=z)
            for cfg_name in configs:
                cfg = build_configuration(cfg_name)
                d_dhf, shell_dhf = many_electron_edm_perturbative(
                    basis,
                    config=cfg,
                    g_pt=args.g_pt,
                    sigma=args.sigma,
                    pt_profile=args.pt_profile,
                )
                layered = apply_surrogate_layers(
                    shell_contributions_dhf=shell_dhf,
                    config=cfg,
                    z_nuc=float(z),
                    model=model,
                )
                delta_rpa = layered.d_rpa - layered.d_dhf
                delta_sigma = layered.d_sigma - layered.d_rpa
                rows.append(
                    {
                        "Z": z,
                        "n_max": nmax,
                        "config": cfg_name,
                        "d_dhf": layered.d_dhf,
                        "d_rpa": layered.d_rpa,
                        "d_sigma": layered.d_sigma,
                        "delta_rpa": delta_rpa,
                        "delta_sigma": delta_sigma,
                        "rel_rpa_vs_dhf": abs(delta_rpa) / max(abs(layered.d_dhf), 1e-30),
                        "rel_sigma_vs_rpa": abs(delta_sigma) / max(abs(delta_rpa), 1e-30),
                    }
                )
                for s in layered.shell_results:
                    shell_rows.append(
                        {
                            "Z": z,
                            "n_max": nmax,
                            "config": cfg_name,
                            "shell": s.label,
                            "d_dhf": s.d_dhf,
                            "d_rpa": s.d_rpa,
                            "d_sigma": s.d_sigma,
                            "f_rpa": s.f_rpa,
                            "f_sigma": s.f_sigma,
                            "shell_sign_stable": (np.sign(s.d_dhf) == np.sign(s.d_sigma)) or (abs(s.d_dhf) < 1e-30),
                            "shell_layer_monotonic": abs(s.d_sigma) >= abs(s.d_rpa) >= abs(s.d_dhf),
                        }
                    )

    df = pd.DataFrame(rows)
    sdf = pd.DataFrame(shell_rows)
    df.to_csv(out_dir / "layer_totals.csv", index=False)
    sdf.to_csv(out_dir / "layer_shells.csv", index=False)

    # Gates
    med_rel_rpa = float(df["rel_rpa_vs_dhf"].median())
    med_rel_sigma = float(df["rel_sigma_vs_rpa"].median())
    sign_frac = float(sdf["shell_sign_stable"].mean())
    mono_frac = float(sdf["shell_layer_monotonic"].mean())

    spread = (
        df.groupby(["Z", "config"], as_index=False)
        .agg(sigma_max=("d_sigma", "max"), sigma_min=("d_sigma", "min"), sigma_mean=("d_sigma", "mean"))
        .assign(rel_spread=lambda d: (d["sigma_max"] - d["sigma_min"]).abs() / d["sigma_mean"].abs().clip(lower=1e-30))
    )
    max_basis_spread = float(spread["rel_spread"].max()) if not spread.empty else float("nan")

    gates = {
        "rpa_nontrivial_but_controlled": {
            "value": med_rel_rpa,
            "criterion": "median |delta_rpa / d_dhf| between 0.05 and 0.80",
            "pass": 0.05 < med_rel_rpa < 0.80,
        },
        "sigma_subleading_to_rpa": {
            "value": med_rel_sigma,
            "criterion": "median |delta_sigma / delta_rpa| < 0.35",
            "pass": med_rel_sigma < 0.35,
        },
        "shell_sign_stability": {
            "value": sign_frac,
            "criterion": "fraction >= 0.99",
            "pass": sign_frac >= 0.99,
        },
        "shell_layer_monotonicity": {
            "value": mono_frac,
            "criterion": "fraction >= 0.99",
            "pass": mono_frac >= 0.99,
        },
        "sigma_layer_basis_stability": {
            "value": max_basis_spread,
            "criterion": "max relative spread across n_max <= 0.05",
            "pass": bool(np.isfinite(max_basis_spread) and max_basis_spread <= 0.05),
        },
    }
    all_pass = all(v["pass"] for v in gates.values())

    # Figures: layers vs Z at max n_max
    n_ref = max(nmax_values)
    dref = df[df["n_max"] == n_ref].copy()
    fig, axes = plt.subplots(1, len(configs), figsize=(5.2 * len(configs), 4.2), squeeze=False)
    for j, cfg in enumerate(configs):
        ax = axes[0, j]
        sub = dref[dref["config"] == cfg].sort_values("Z")
        ax.plot(sub["Z"], np.abs(sub["d_dhf"]), "o-", label="DHF-like")
        ax.plot(sub["Z"], np.abs(sub["d_rpa"]), "s-", label="+RPA-like")
        ax.plot(sub["Z"], np.abs(sub["d_sigma"]), "^-", label="+Sigma-like")
        ax.set_yscale("log")
        ax.set_xlabel("Z")
        ax.set_title(cfg)
        ax.grid(alpha=0.25, which="both")
        if j == 0:
            ax.set_ylabel(r"|d| (a.u.)")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Many-body surrogate ablation at n_max={n_ref}")
    fig.tight_layout()
    p_layers = fig_dir / "manybody_surrogate_layers_vs_z.png"
    fig.savefig(p_layers, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for cfg in configs:
        sub = dref[dref["config"] == cfg].sort_values("Z")
        ax.plot(sub["Z"], sub["rel_rpa_vs_dhf"], "o-", label=f"{cfg}: RPA/DHF")
        ax.plot(sub["Z"], sub["rel_sigma_vs_rpa"], "s--", label=f"{cfg}: Sigma/RPA")
    ax.set_xlabel("Z")
    ax.set_ylabel("relative increment")
    ax.set_title("Surrogate correlation increment hierarchy")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncols=2, frameon=False)
    fig.tight_layout()
    p_rel = fig_dir / "manybody_surrogate_relative_increments.png"
    fig.savefig(p_rel, dpi=220)
    plt.close(fig)

    summary = {
        "config": {
            "z_values": z_values,
            "nmax_values": nmax_values,
            "configs": configs,
            "g_pt": args.g_pt,
            "sigma": args.sigma,
            "pt_profile": args.pt_profile,
            "surrogate_model": model.__dict__,
        },
        "metrics": {
            "median_rel_rpa_vs_dhf": med_rel_rpa,
            "median_rel_sigma_vs_rpa": med_rel_sigma,
            "shell_sign_stability_frac": sign_frac,
            "shell_monotonicity_frac": mono_frac,
            "max_sigma_layer_basis_spread": max_basis_spread,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "layer_totals": str(out_dir / "layer_totals.csv"),
            "layer_shells": str(out_dir / "layer_shells.csv"),
            "fig_layers": str(p_layers),
            "fig_relative": str(p_rel),
        },
        "note": "surrogate correlation layers (DHF-like/RPA-like/Sigma-like), not full DHF/MBPT many-body theory",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Many-Body Surrogate Ablation Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Gates",
    ]
    for k, v in gates.items():
        md.append(f"- `{k}`: {'PASS' if v['pass'] else 'FAIL'} (value={float(v['value']):.6e}; {v['criterion']})")
    md.extend(
        [
            "",
            "## Scope note",
            "- This is an explicit surrogate hierarchy to stress-test correction layering discipline.",
            "- It does not replace full DHF/MBPT/CI or coupled-cluster many-body calculations.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
