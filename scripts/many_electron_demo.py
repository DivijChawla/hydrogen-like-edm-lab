#!/usr/bin/env python3
"""Independent-particle many-electron demo for atom-like configurations."""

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
from hydrogen_edm.many_electron import (
    build_configuration,
    many_electron_edm_diagonalized,
    many_electron_edm_perturbative,
)


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_str_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/many_electron_demo")
    p.add_argument("--z-values", default="3,11,19,37")
    p.add_argument("--configs", default="hydrogen_1s,helium_like_1s2,lithium_like,sodium_like,neon_like")
    p.add_argument("--n-max", type=int, default=8)
    p.add_argument("--g-pt", type=float, default=5e-4)
    p.add_argument("--sigma", type=float, default=0.35)
    p.add_argument("--pt-profile", default="gaussian", choices=["gaussian", "yukawa"])
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    z_values = parse_int_list(args.z_values)
    configs = parse_str_list(args.configs)

    rows = []
    contrib_rows = []
    for z in z_values:
        basis = build_nlm_basis(n_max=args.n_max, z_nuc=z)
        for cfg_name in configs:
            cfg = build_configuration(cfg_name)
            d_pert, c_pert = many_electron_edm_perturbative(
                basis,
                config=cfg,
                g_pt=args.g_pt,
                sigma=args.sigma,
                pt_profile=args.pt_profile,
            )
            d_diag, c_diag = many_electron_edm_diagonalized(
                basis,
                config=cfg,
                g_pt=args.g_pt,
                sigma=args.sigma,
                pt_profile=args.pt_profile,
                e_field=0.0,
            )
            rows.append(
                {
                    "Z": z,
                    "config": cfg_name,
                    "n_max": args.n_max,
                    "g_pt": args.g_pt,
                    "sigma": args.sigma,
                    "pt_profile": args.pt_profile,
                    "d_perturbative_total": d_pert,
                    "d_diagonalized_total": d_diag,
                    "abs_method_gap": abs(d_diag - d_pert),
                }
            )
            for label, val in c_pert.items():
                contrib_rows.append({"Z": z, "config": cfg_name, "shell": label, "d_shell_perturbative": val})
            for label, val in c_diag.items():
                contrib_rows.append({"Z": z, "config": cfg_name, "shell": label, "d_shell_diagonalized": val})

    df = pd.DataFrame(rows)
    cdf = pd.DataFrame(contrib_rows)
    df.to_csv(out_dir / "many_electron_totals.csv", index=False)
    cdf.to_csv(out_dir / "many_electron_shell_contributions.csv", index=False)

    # Figure 1: total signal by Z for each configuration
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for cfg in configs:
        s = df[df["config"] == cfg].sort_values("Z")
        ax.plot(s["Z"], np.abs(s["d_perturbative_total"]), "o-", lw=1.8, label=cfg)
    ax.set_yscale("log")
    ax.set_xlabel("Z")
    ax.set_ylabel(r"$|D_{atom}^{IP}|$ (a.u.)")
    ax.set_title("Independent-particle many-electron proxy: total CP/T-odd signal")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, ncols=2)
    fig.tight_layout()
    fig_total = fig_dir / "many_electron_totals_vs_Z.png"
    fig.savefig(fig_total, dpi=220)
    plt.close(fig)

    # Figure 2: shell decomposition for sodium_like at first Z
    z0 = z_values[0]
    sub = cdf[(cdf["config"] == "sodium_like") & (cdf["Z"] == z0)]
    if not sub.empty:
        psub = sub.dropna(subset=["d_shell_perturbative"])
        shell_vals = psub.groupby("shell", as_index=False)["d_shell_perturbative"].sum()
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.bar(shell_vals["shell"], shell_vals["d_shell_perturbative"])
        ax.set_ylabel(r"shell contribution (a.u.)")
        ax.set_title(f"sodium_like shell decomposition at Z={z0}")
        ax.grid(alpha=0.25, axis="y")
        fig.tight_layout()
        fig_shell = fig_dir / "many_electron_sodium_shell_decomposition.png"
        fig.savefig(fig_shell, dpi=220)
        plt.close(fig)
    else:
        fig_shell = None

    summary = {
        "rows": int(len(df)),
        "configs": configs,
        "z_values": z_values,
        "files": {
            "totals_csv": str(out_dir / "many_electron_totals.csv"),
            "shell_csv": str(out_dir / "many_electron_shell_contributions.csv"),
            "fig_totals": str(fig_total),
            "fig_shell": str(fig_shell) if fig_shell is not None else None,
        },
        "note": "independent-particle many-electron proxy, not correlated many-body theory",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
