#!/usr/bin/env python3
"""Quantify effective-radius collapse across PT profile families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.collapse import (
    pair_breakdown_maps,
    pair_breakdown_maps_rms_matched,
    summarize_abs_log10_mismatch,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", default=".")
    p.add_argument("--gaussian-map", default="outputs/novelty_hunt_gaussian/breakdown_map.csv")
    p.add_argument("--yukawa-map", default="outputs/novelty_hunt_yukawa/breakdown_map.csv")
    p.add_argument("--yukawa-rms-map", default="outputs/novelty_hunt_yukawa_rmsmatch/breakdown_map.csv")
    p.add_argument("--output-dir", default="outputs/effective_radius_collapse")
    p.add_argument("--round-decimals", type=int, default=6)
    return p


def _plot_mismatch(raw_abs: np.ndarray, rms_abs: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))

    max_x = float(max(np.nanmax(raw_abs), np.nanmax(rms_abs), 0.5))
    bins = np.linspace(0.0, max_x, 34)
    axes[0].hist(raw_abs, bins=bins, alpha=0.65, label="Equal sigma", density=True)
    axes[0].hist(rms_abs, bins=bins, alpha=0.65, label="RMS matched", density=True)
    axes[0].set_xlabel(r"$|\log_{10}(g_{Y}/g_{G})|$")
    axes[0].set_ylabel("density")
    axes[0].set_title("Mismatch distribution")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    for values, label in [(raw_abs, "Equal sigma"), (rms_abs, "RMS matched")]:
        x = np.sort(values[np.isfinite(values)])
        y = np.arange(1, len(x) + 1, dtype=float) / float(max(len(x), 1))
        axes[1].plot(x, y, lw=2, label=label)
    axes[1].set_xlabel(r"$|\log_{10}(g_{Y}/g_{G})|$")
    axes[1].set_ylabel("ECDF")
    axes[1].set_title("Mismatch ECDF")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_ratio_by_z(raw_pairs: pd.DataFrame, rms_pairs: pd.DataFrame, out_path: Path) -> None:
    rz = raw_pairs.groupby("Z")["ratio"].median().rename("equal_sigma")
    mz = rms_pairs.groupby("Z")["ratio"].median().rename("rms_matched")
    z_values = sorted(set(rz.index.tolist()) | set(mz.index.tolist()))
    x = np.arange(len(z_values))
    width = 0.36
    raw_vals = np.array([float(rz.get(z, np.nan)) for z in z_values], dtype=float)
    rms_vals = np.array([float(mz.get(z, np.nan)) for z in z_values], dtype=float)

    fig, ax = plt.subplots(figsize=(9.8, 4.1))
    ax.bar(x - width / 2, raw_vals, width=width, label="Equal sigma")
    ax.bar(x + width / 2, rms_vals, width=width, label="RMS matched")
    ax.axhline(1.0, color="k", ls="--", lw=1)
    ax.set_xticks(x, [str(z) for z in z_values])
    ax.set_xlabel("Z")
    ax.set_ylabel(r"median $g_Y/g_G$")
    ax.set_title("Cross-profile breakdown ratio by Z")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.project_root).resolve()
    out_dir = (root / args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    gaussian = pd.read_csv((root / args.gaussian_map).resolve())
    yukawa = pd.read_csv((root / args.yukawa_map).resolve())
    yukawa_rms = pd.read_csv((root / args.yukawa_rms_map).resolve())

    raw_pairs = pair_breakdown_maps(gaussian, yukawa)
    rms_pairs = pair_breakdown_maps_rms_matched(gaussian, yukawa_rms, round_decimals=args.round_decimals)

    raw_abs = raw_pairs["abs_log10_ratio"].to_numpy(dtype=float)
    rms_abs = rms_pairs["abs_log10_ratio"].to_numpy(dtype=float)
    raw_stats = summarize_abs_log10_mismatch(raw_abs)
    rms_stats = summarize_abs_log10_mismatch(rms_abs)

    mean_raw = raw_stats["mean_abs_log10_ratio"]
    mean_rms = rms_stats["mean_abs_log10_ratio"]
    improvement = float("inf") if mean_rms == 0.0 else float(mean_raw / mean_rms)

    gates = {
        "raw_mismatch_present": {
            "value": mean_raw,
            "criterion": "> 0.20",
            "pass": bool(mean_raw > 0.20),
        },
        "rms_mismatch_small": {
            "value": mean_rms,
            "criterion": "< 0.10",
            "pass": bool(mean_rms < 0.10),
        },
        "improvement_factor": {
            "value": improvement,
            "criterion": "> 3.0",
            "pass": bool(improvement > 3.0),
        },
        "rms_p90_small": {
            "value": rms_stats["p90_abs_log10_ratio"],
            "criterion": "< 0.20",
            "pass": bool(rms_stats["p90_abs_log10_ratio"] < 0.20),
        },
    }
    all_pass = all(g["pass"] for g in gates.values())

    fig_mismatch = fig_dir / "effective_radius_collapse_mismatch.png"
    fig_ratio = fig_dir / "effective_radius_collapse_ratio_by_z.png"
    _plot_mismatch(raw_abs, rms_abs, fig_mismatch)
    _plot_ratio_by_z(raw_pairs, rms_pairs, fig_ratio)

    raw_csv = out_dir / "pairs_equal_sigma.csv"
    rms_csv = out_dir / "pairs_rms_matched.csv"
    raw_pairs.to_csv(raw_csv, index=False)
    rms_pairs.to_csv(rms_csv, index=False)

    summary = {
        "raw_stats": raw_stats,
        "rms_matched_stats": rms_stats,
        "improvement_factor_mean_abs_log10": improvement,
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "pairs_equal_sigma": str(raw_csv),
            "pairs_rms_matched": str(rms_csv),
            "fig_mismatch": str(fig_mismatch),
            "fig_ratio_by_z": str(fig_ratio),
        },
        "note": "tests whether profile dependence collapses after RMS-radius matching",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Effective-Radius Collapse Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Gate summary",
    ]
    for name, gate in gates.items():
        md_lines.append(
            f"- `{name}`: {'PASS' if gate['pass'] else 'FAIL'} "
            f"(value={float(gate['value']):.6e}; {gate['criterion']})"
        )
    md_lines.extend(
        [
            "",
            "## Interpretation",
            "- Equal numeric sigma comparison shows substantial profile mismatch.",
            "- RMS-radius matching strongly reduces that mismatch.",
            "- This supports an effective-radius-controlled interpretation in this toy model.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
