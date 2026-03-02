#!/usr/bin/env python3
"""Cross-profile phase audit for upgraded one-electron Dirac-SPS runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _classify_z_phase(neg_frac: float, pos_frac: float, cutoff: float = 0.8) -> str:
    if neg_frac >= cutoff:
        return "robust_negative"
    if pos_frac >= cutoff:
        return "robust_positive"
    return "mixed_or_unresolved"


def _load_run(run_dir: Path) -> dict[str, object]:
    summary_path = run_dir / "summary.json"
    robust_path = run_dir / "threshold_robustness.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing summary: {summary_path}")
    if not robust_path.exists():
        raise FileNotFoundError(f"missing threshold table: {robust_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    robust = pd.read_csv(robust_path)
    fit = summary["fit"]

    neg_frac = float(np.mean(robust["exp_Z_hi"].to_numpy(float) < 0.0))
    pos_frac = float(np.mean(robust["exp_Z_lo"].to_numpy(float) > 0.0))
    sigma_pos_frac = float(np.mean(robust["exp_sigma_lo"].to_numpy(float) > 0.0))

    return {
        "run_dir": str(run_dir),
        "profile": str(summary.get("nuclear_profile", run_dir.name)),
        "fit": fit,
        "robust": robust,
        "z_neg_frac": neg_frac,
        "z_pos_frac": pos_frac,
        "sigma_pos_frac": sigma_pos_frac,
        "z_phase": _classify_z_phase(neg_frac, pos_frac),
    }


def _make_overview_figure(rows: list[dict[str, object]], out_path: Path) -> None:
    labels = [str(r["profile"]) for r in rows]
    x = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

    for i, r in enumerate(rows):
        fit = r["fit"]
        ez = float(fit["exp_Z"])
        ez_lo = float(fit["exp_Z_lo"])
        ez_hi = float(fit["exp_Z_hi"])
        es = float(fit["exp_sigma"])
        es_lo = float(fit["exp_sigma_lo"])
        es_hi = float(fit["exp_sigma_hi"])
        axes[0].errorbar(
            [i - 0.06],
            [ez],
            yerr=[[ez - ez_lo], [ez_hi - ez]],
            fmt="o",
            capsize=4,
            color="tab:blue",
        )
        axes[0].errorbar(
            [i + 0.06],
            [es],
            yerr=[[es - es_lo], [es_hi - es]],
            fmt="s",
            capsize=4,
            color="tab:orange",
        )

    axes[0].axhline(0.0, color="k", ls="--", lw=1.0)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("exponent")
    axes[0].set_title("Main-fit exponents with 90% CIs")
    axes[0].grid(alpha=0.25)
    axes[0].plot([], [], "o", color="tab:blue", label="exp_Z")
    axes[0].plot([], [], "s", color="tab:orange", label="exp_sigma")
    axes[0].legend(frameon=False, loc="best")

    widths = 0.32
    neg = [float(r["z_neg_frac"]) for r in rows]
    pos = [float(r["z_pos_frac"]) for r in rows]
    sig = [float(r["sigma_pos_frac"]) for r in rows]
    axes[1].bar(x - widths, neg, width=widths, label="frac(exp_Z_hi<0)", color="tab:blue")
    axes[1].bar(x, pos, width=widths, label="frac(exp_Z_lo>0)", color="tab:green")
    axes[1].bar(x + widths, sig, width=widths, label="frac(exp_sigma_lo>0)", color="tab:orange")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("fraction of thresholds")
    axes[1].set_title("Threshold sign-stability")
    axes[1].grid(alpha=0.25, axis="y")
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _make_threshold_curve_figure(rows: list[dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for idx, row in enumerate(rows):
        robust = row["robust"]
        c = colors[idx % len(colors)]
        lbl = str(row["profile"])
        x = robust["threshold"].to_numpy(float)

        ez = robust["exp_Z"].to_numpy(float)
        ez_lo = robust["exp_Z_lo"].to_numpy(float)
        ez_hi = robust["exp_Z_hi"].to_numpy(float)
        axes[0].semilogx(x, ez, "o-", color=c, lw=1.3, ms=4, label=lbl)
        axes[0].fill_between(x, ez_lo, ez_hi, color=c, alpha=0.12)

        es = robust["exp_sigma"].to_numpy(float)
        es_lo = robust["exp_sigma_lo"].to_numpy(float)
        es_hi = robust["exp_sigma_hi"].to_numpy(float)
        axes[1].semilogx(x, es, "o-", color=c, lw=1.3, ms=4, label=lbl)
        axes[1].fill_between(x, es_lo, es_hi, color=c, alpha=0.12)

    axes[0].axhline(0.0, color="k", ls="--", lw=1.0)
    axes[0].set_xlabel("gap threshold")
    axes[0].set_ylabel("exp_Z")
    axes[0].set_title("Z-exponent vs threshold")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].axhline(0.0, color="k", ls="--", lw=1.0)
    axes[1].set_xlabel("gap threshold")
    axes[1].set_ylabel("exp_sigma")
    axes[1].set_title("Sigma-exponent vs threshold")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--run-dirs",
        default=(
            "outputs/dirac_sps_novelty_upgraded_broad_n468_gaussian,"
            "outputs/dirac_sps_novelty_upgraded_broad_n468_yukawa"
        ),
    )
    parser.add_argument("--output-dir", default="outputs/dirac_profile_phase_audit")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = (root / args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = [d.strip() for d in str(args.run_dirs).split(",") if d.strip()]
    rows = [_load_run((root / rd).resolve()) for rd in run_dirs]

    rows_sorted = sorted(rows, key=lambda r: str(r["profile"]))
    table_rows = []
    for r in rows_sorted:
        fit = r["fit"]
        table_rows.append(
            {
                "profile": r["profile"],
                "run_dir": r["run_dir"],
                "exp_Z": float(fit["exp_Z"]),
                "exp_Z_lo": float(fit["exp_Z_lo"]),
                "exp_Z_hi": float(fit["exp_Z_hi"]),
                "exp_sigma": float(fit["exp_sigma"]),
                "exp_sigma_lo": float(fit["exp_sigma_lo"]),
                "exp_sigma_hi": float(fit["exp_sigma_hi"]),
                "z_neg_frac": float(r["z_neg_frac"]),
                "z_pos_frac": float(r["z_pos_frac"]),
                "sigma_pos_frac": float(r["sigma_pos_frac"]),
                "z_phase": str(r["z_phase"]),
            }
        )
    table = pd.DataFrame(table_rows)

    sigma_separated = False
    z_phase_divergence = False
    if len(table) >= 2:
        lo = table["exp_sigma_lo"].to_numpy(float)
        hi = table["exp_sigma_hi"].to_numpy(float)
        sigma_separated = bool(np.nanmin(hi) < np.nanmax(lo) or np.nanmin(lo) > np.nanmax(hi))
        z_phase_divergence = len(set(table["z_phase"].astype(str))) > 1

    all_sigma_positive = bool(np.all(table["sigma_pos_frac"].to_numpy(float) >= 0.75))
    gate_pass = bool(sigma_separated and z_phase_divergence and all_sigma_positive)

    csv_path = out_dir / "profile_phase_table.csv"
    fig_overview = fig_dir / "profile_phase_overview.png"
    fig_thresholds = fig_dir / "profile_threshold_curves.png"
    table.to_csv(csv_path, index=False)
    _make_overview_figure(rows_sorted, fig_overview)
    _make_threshold_curve_figure(rows_sorted, fig_thresholds)

    summary = {
        "runs": run_dirs,
        "n_profiles": int(len(table)),
        "gates": {
            "sigma_exponent_separated": sigma_separated,
            "z_phase_divergence": z_phase_divergence,
            "sigma_positive_threshold_stability": all_sigma_positive,
            "all_pass": gate_pass,
        },
        "files": {
            "table": str(csv_path),
            "fig_overview": str(fig_overview),
            "fig_thresholds": str(fig_thresholds),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Dirac Profile Phase Audit",
        "",
        "## Snapshot",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"- `{row['profile']}`: exp_Z={row['exp_Z']:.3f} [{row['exp_Z_lo']:.3f}, {row['exp_Z_hi']:.3f}], "
            f"exp_sigma={row['exp_sigma']:.3f} [{row['exp_sigma_lo']:.3f}, {row['exp_sigma_hi']:.3f}], "
            f"z_phase={row['z_phase']}"
        )
    lines.extend(
        [
            "",
            "## Gates",
            f"- sigma exponent intervals separated: {sigma_separated}",
            f"- z-phase differs across profiles: {z_phase_divergence}",
            f"- sigma exponent stays positive for most thresholds: {all_sigma_positive}",
            f"- combined gate: {gate_pass}",
            "",
            "Scope: one-electron Dirac-Coulomb model; not a many-body discovery claim.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
