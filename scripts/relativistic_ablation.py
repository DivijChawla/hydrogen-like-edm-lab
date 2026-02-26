#!/usr/bin/env python3
"""Relativistic benchmark + ablation audit toward discovery-grade rigor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.basis_dirac import build_dirac_basis
from hydrogen_edm.dirac_sps import dirac_sps_edm_diagonalized, dirac_sps_edm_perturbative
from hydrogen_edm.relativistic_models import (
    dirac_energy_au,
    nonrel_energy_au,
    pauli_2p_fine_splitting_au,
    pauli_fine_structure_energy_au,
)


def _parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _levels() -> list[dict[str, float | int | str]]:
    return [
        {"label": "1s1/2", "n": 1, "j": 0.5, "kappa": -1},
        {"label": "2s1/2", "n": 2, "j": 0.5, "kappa": -1},
        {"label": "2p1/2", "n": 2, "j": 0.5, "kappa": 1},
        {"label": "2p3/2", "n": 2, "j": 1.5, "kappa": -2},
        {"label": "3p1/2", "n": 3, "j": 0.5, "kappa": 1},
        {"label": "3p3/2", "n": 3, "j": 1.5, "kappa": -2},
    ]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/relativistic_ablation")
    p.add_argument("--z-values", default="1,5,10,20,30,40,50")
    p.add_argument("--split-fit-z-max", type=int, default=30)
    p.add_argument("--sps-z-values", default="10,20,30,40,50")
    p.add_argument("--n-max", type=int, default=6)
    p.add_argument("--c-s", type=float, default=1e-4)
    p.add_argument("--sigma", type=float, default=0.2)
    p.add_argument("--nuclear-profile", default="gaussian", choices=["gaussian", "yukawa"])
    p.add_argument("--small-component-scales", default="0.0,0.5,1.0")
    return p


def main() -> None:
    args = build_parser().parse_args()

    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    z_values = _parse_int_list(args.z_values)
    sps_z_values = _parse_int_list(args.sps_z_values)
    scales = sorted(_parse_float_list(args.small_component_scales))
    lvls = _levels()

    # --- Energy benchmark table: NR vs Pauli vs exact Dirac ---
    e_rows: list[dict[str, float | int | str]] = []
    for z in z_values:
        for lv in lvls:
            n = int(lv["n"])
            j = float(lv["j"])
            kappa = int(lv["kappa"])
            e_nr = nonrel_energy_au(n, z)
            e_p = pauli_fine_structure_energy_au(n, j, z)
            e_d = dirac_energy_au(n, kappa, z)
            e_rows.append(
                {
                    "Z": z,
                    "level": str(lv["label"]),
                    "n": n,
                    "j": j,
                    "kappa": kappa,
                    "E_nonrel": e_nr,
                    "E_pauli": e_p,
                    "E_dirac": e_d,
                    "abs_err_nonrel": abs(e_nr - e_d),
                    "abs_err_pauli": abs(e_p - e_d),
                }
            )
    e_df = pd.DataFrame(e_rows)
    e_summary = (
        e_df.groupby("Z", as_index=False)
        .agg(mae_nonrel=("abs_err_nonrel", "mean"), mae_pauli=("abs_err_pauli", "mean"))
        .assign(improvement_factor=lambda d: d["mae_nonrel"] / d["mae_pauli"])
    )

    # --- Fine splitting benchmark ---
    s_rows: list[dict[str, float | int]] = []
    for z in z_values:
        split_d = dirac_energy_au(2, -2, z) - dirac_energy_au(2, 1, z)
        split_p = pauli_2p_fine_splitting_au(z)
        s_rows.append(
            {
                "Z": z,
                "split_dirac_2p": split_d,
                "split_pauli_2p": split_p,
                "rel_err_pauli_vs_dirac": abs(split_p - split_d) / max(abs(split_d), 1e-30),
            }
        )
    s_df = pd.DataFrame(s_rows)
    s_fit = s_df[(s_df["Z"] >= 5) & (s_df["Z"] <= args.split_fit_z_max)].copy()
    slope = float(np.polyfit(np.log(s_fit["Z"].to_numpy(float)), np.log(np.abs(s_fit["split_dirac_2p"])), 1)[0])

    # --- Small-component ablation for Dirac-SPS observable ---
    a_rows: list[dict[str, float | int]] = []
    for z in sps_z_values:
        basis = build_dirac_basis(n_max=args.n_max, z_nuc=z, m_j_filter=[-0.5, 0.5])
        for sc in scales:
            d_pert = dirac_sps_edm_perturbative(
                basis,
                c_s=args.c_s,
                sigma=args.sigma,
                nuclear_profile=args.nuclear_profile,
                small_component_scale=sc,
            )
            d_diag = dirac_sps_edm_diagonalized(
                basis,
                c_s=args.c_s,
                sigma=args.sigma,
                nuclear_profile=args.nuclear_profile,
                small_component_scale=sc,
            )
            a_rows.append(
                {
                    "Z": z,
                    "small_component_scale": sc,
                    "d_perturbative": d_pert,
                    "d_diagonalized": d_diag,
                    "abs_method_gap": abs(d_diag - d_pert),
                    "rel_method_gap": abs(d_diag - d_pert) / max(abs(d_diag), 1e-30),
                }
            )
    a_df = pd.DataFrame(a_rows)

    # Gates
    min_improve = float(e_summary["improvement_factor"].min())
    split_low = s_df[s_df["Z"] <= args.split_fit_z_max]
    max_split_rel = float(split_low["rel_err_pauli_vs_dirac"].max())
    expected_exp = 4.0

    has_zero = any(abs(x) < 1e-14 for x in scales)
    has_half = any(abs(x - 0.5) < 1e-14 for x in scales)
    has_one = any(abs(x - 1.0) < 1e-14 for x in scales)
    g_zero = True
    g_monotonic = True
    quad_ratio = float("nan")
    if has_zero:
        zsub = a_df[np.isclose(a_df["small_component_scale"], 0.0)]
        g_zero = bool(
            (np.max(np.abs(zsub["d_diagonalized"])) < 1e-14)
            and (np.max(np.abs(zsub["d_perturbative"])) < 1e-14)
        )
    if has_half and has_one:
        merged = (
            a_df[np.isclose(a_df["small_component_scale"], 0.5)][["Z", "d_diagonalized"]]
            .rename(columns={"d_diagonalized": "d_half"})
            .merge(
                a_df[np.isclose(a_df["small_component_scale"], 1.0)][["Z", "d_diagonalized"]].rename(
                    columns={"d_diagonalized": "d_one"}
                ),
                on="Z",
                how="inner",
            )
        )
        g_monotonic = bool(np.all(np.abs(merged["d_one"]) > np.abs(merged["d_half"])))
        ratios = np.abs(merged["d_one"]) / np.maximum(np.abs(merged["d_half"]), 1e-30)
        quad_ratio = float(np.median(ratios))

    gates = {
        "pauli_vs_nonrel_energy_mae": {
            "value": min_improve,
            "criterion": "> 5x improvement across tested Z",
            "pass": min_improve > 5.0,
        },
        "2p_split_pauli_accuracy_lowZ": {
            "value": max_split_rel,
            "criterion": "< 5% relative error for Z <= split-fit-z-max",
            "pass": max_split_rel < 0.05,
        },
        "2p_split_dirac_scaling_exponent": {
            "value": slope,
            "criterion": "between 3.7 and 4.3",
            "pass": 3.7 < slope < 4.3,
        },
        "sps_small_component_zero_limit": {
            "value": float(g_zero),
            "criterion": "scale=0 gives near-zero signal",
            "pass": bool(g_zero),
        },
        "sps_small_component_monotonicity": {
            "value": float(g_monotonic),
            "criterion": "|d(scale=1)| > |d(scale=0.5)| for all tested Z",
            "pass": bool(g_monotonic),
        },
        "sps_scale_ratio_near_linear": {
            "value": quad_ratio,
            "criterion": "median |d1/d0.5| between 1.6 and 2.4 (near-linear response)",
            "pass": (np.isfinite(quad_ratio) and 1.6 < quad_ratio < 2.4),
        },
    }
    all_pass = all(v["pass"] for v in gates.values())

    # Figures
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.loglog(e_summary["Z"], e_summary["mae_nonrel"], "o-", label="NR vs Dirac MAE")
    ax.loglog(e_summary["Z"], e_summary["mae_pauli"], "s-", label="Pauli vs Dirac MAE")
    ax.set_xlabel("Z")
    ax.set_ylabel("mean absolute energy error (a.u.)")
    ax.set_title("Relativistic hierarchy benchmark (one-electron)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_energy = fig_dir / "relativistic_energy_mae_vs_z.png"
    fig.savefig(p_energy, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.loglog(s_df["Z"], np.abs(s_df["split_dirac_2p"]), "o-", label="Dirac 2p splitting")
    ax.loglog(s_df["Z"], np.abs(s_df["split_pauli_2p"]), "s--", label="Pauli leading-order")
    zfit = np.array(sorted(s_fit["Z"].to_list()), dtype=float)
    yfit0 = np.abs(s_fit.loc[s_fit["Z"] == int(zfit[0]), "split_dirac_2p"].iloc[0])
    guide = yfit0 * (zfit / zfit[0]) ** slope
    ax.loglog(zfit, guide, "k:", lw=1.2, label=rf"Dirac fit ~ Z$^{{{slope:.2f}}}$")
    ax.set_xlabel("Z")
    ax.set_ylabel(r"|E(2p$_{3/2}$)-E(2p$_{1/2}$)| (a.u.)")
    ax.set_title("2p fine-structure splitting benchmark")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    p_split = fig_dir / "relativistic_2p_split_vs_z.png"
    fig.savefig(p_split, dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for z in sorted(a_df["Z"].unique()):
        sub = a_df[a_df["Z"] == z].sort_values("small_component_scale")
        ax.plot(sub["small_component_scale"], np.abs(sub["d_diagonalized"]), "o-", label=f"Z={z}")
    ax.set_xlabel("small-component scale")
    ax.set_ylabel(r"|d$_{diag}$| (a.u.)")
    ax.set_title("Dirac-SPS small-component ablation")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncols=2, fontsize=8, frameon=False)
    fig.tight_layout()
    p_sps = fig_dir / "relativistic_sps_small_component_ablation.png"
    fig.savefig(p_sps, dpi=220)
    plt.close(fig)

    # Save tables
    e_df.to_csv(out_dir / "energy_level_table.csv", index=False)
    e_summary.to_csv(out_dir / "energy_summary_by_z.csv", index=False)
    s_df.to_csv(out_dir / "fine_splitting_table.csv", index=False)
    a_df.to_csv(out_dir / "sps_small_component_ablation.csv", index=False)

    summary = {
        "config": {
            "z_values": z_values,
            "split_fit_z_max": args.split_fit_z_max,
            "sps_z_values": sps_z_values,
            "n_max": args.n_max,
            "c_s": args.c_s,
            "sigma": args.sigma,
            "nuclear_profile": args.nuclear_profile,
            "small_component_scales": scales,
        },
        "energy_summary": {
            "min_improvement_factor": min_improve,
            "max_improvement_factor": float(e_summary["improvement_factor"].max()),
        },
        "fine_splitting_summary": {
            "dirac_exponent_lowZ": slope,
            "expected_exponent": expected_exp,
            "max_pauli_rel_err_lowZ": max_split_rel,
        },
        "sps_ablation_summary": {
            "median_ratio_d1_over_d05": quad_ratio,
            "has_scale0": has_zero,
            "has_scale05": has_half,
            "has_scale1": has_one,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "energy_table": str(out_dir / "energy_level_table.csv"),
            "energy_summary": str(out_dir / "energy_summary_by_z.csv"),
            "split_table": str(out_dir / "fine_splitting_table.csv"),
            "sps_ablation_table": str(out_dir / "sps_small_component_ablation.csv"),
            "fig_energy": str(p_energy),
            "fig_split": str(p_split),
            "fig_sps_ablation": str(p_sps),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Relativistic Benchmark + Ablation Audit",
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
            "- This is a one-electron relativistic hierarchy/ablation audit.",
            "- It is not yet a full DHF/MBPT/CI many-body benchmark.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
