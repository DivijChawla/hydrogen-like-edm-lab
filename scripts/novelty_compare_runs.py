#!/usr/bin/env python3
"""Compare novelty-hunt exponent fits across multiple scan designs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_summary(path: Path, run_name: str) -> dict[str, float | str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    fit = data["breakdown_fit"]
    return {
        "run": run_name,
        "scan_rows": int(data["scan_rows"]),
        "n_points": int(fit["n_points"]),
        "exp_Z": float(fit["exp_Z"]),
        "exp_Z_lo": float(fit["exp_Z_lo"]),
        "exp_Z_hi": float(fit["exp_Z_hi"]),
        "exp_sigma": float(fit["exp_sigma"]),
        "exp_sigma_lo": float(fit["exp_sigma_lo"]),
        "exp_sigma_hi": float(fit["exp_sigma_hi"]),
    }


def make_figure(df: pd.DataFrame, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = df["run"].tolist()
    x = np.arange(len(df))

    z = df["exp_Z"].to_numpy(dtype=float)
    z_lo = df["exp_Z_lo"].to_numpy(dtype=float)
    z_hi = df["exp_Z_hi"].to_numpy(dtype=float)
    axs[0].errorbar(x, z, yerr=[z - z_lo, z_hi - z], fmt="o", capsize=3)
    axs[0].axhline(0.0, color="k", ls="--", lw=1)
    axs[0].set_title("Z exponent across scan designs")
    axs[0].set_xticks(x, labels, rotation=28, ha="right")
    axs[0].set_ylabel("exponent")
    axs[0].grid(alpha=0.25)

    s = df["exp_sigma"].to_numpy(dtype=float)
    s_lo = df["exp_sigma_lo"].to_numpy(dtype=float)
    s_hi = df["exp_sigma_hi"].to_numpy(dtype=float)
    axs[1].errorbar(x, s, yerr=[s - s_lo, s_hi - s], fmt="o", capsize=3, color="tab:orange")
    axs[1].axhline(0.0, color="k", ls="--", lw=1)
    axs[1].set_title("sigma exponent across scan designs")
    axs[1].set_xticks(x, labels, rotation=28, ha="right")
    axs[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = root / "outputs" / "novelty_hunt"
    out_fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        ("broad_default", root / "outputs" / "novelty_hunt" / "summary.json"),
        ("focused_wide_sigma", root / "outputs" / "novelty_hunt_focused" / "summary.json"),
        ("focused_stable_sigma", root / "outputs" / "novelty_hunt_focused_stable" / "summary.json"),
        ("focused_stable_sigma_fineg", root / "outputs" / "novelty_hunt_focused_fineg" / "summary.json"),
        ("slice_default_no_nmax_stack", root / "outputs" / "novelty_hunt_slice" / "summary.json"),
    ]

    rows = []
    missing: list[str] = []
    for run_name, path in runs:
        if path.exists():
            rows.append(load_summary(path, run_name))
        else:
            missing.append(str(path))

    if not rows:
        raise FileNotFoundError("No novelty summary files found; run novelty-hunt scans first.")

    df = pd.DataFrame(rows)
    csv_path = out_dir / "scan_comparison.csv"
    fig_path = out_fig_dir / "scan_design_exponent_comparison.png"
    df.to_csv(csv_path, index=False)
    make_figure(df, fig_path)

    report = {
        "rows": int(len(df)),
        "csv": str(csv_path),
        "figure": str(fig_path),
        "missing_inputs": missing,
    }
    (out_dir / "scan_comparison_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
