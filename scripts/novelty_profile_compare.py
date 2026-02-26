#!/usr/bin/env python3
"""Compare breakdown-scaling robustness across PT operator profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _sign_stability_negative(robust_df: pd.DataFrame, prefix: str) -> float:
    lo = robust_df[f"{prefix}_lo"].to_numpy(dtype=float)
    hi = robust_df[f"{prefix}_hi"].to_numpy(dtype=float)
    mask = np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(hi[mask] < 0.0))


def _sign_stability_positive(robust_df: pd.DataFrame, prefix: str) -> float:
    lo = robust_df[f"{prefix}_lo"].to_numpy(dtype=float)
    hi = robust_df[f"{prefix}_hi"].to_numpy(dtype=float)
    mask = np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(lo[mask] > 0.0))


def _load_profile_run(run_dir: Path) -> dict[str, float | str]:
    summary_path = run_dir / "summary.json"
    robust_path = run_dir / "threshold_robustness.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")
    if not robust_path.exists():
        raise FileNotFoundError(f"Missing threshold robustness file: {robust_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    robust = pd.read_csv(robust_path)
    fit = summary["breakdown_fit"]

    return {
        "run_dir": str(run_dir),
        "pt_profile": str(summary.get("pt_profile", "unknown")),
        "scan_rows": int(summary["scan_rows"]),
        "n_points": int(fit["n_points"]),
        "exp_Z": float(fit["exp_Z"]),
        "exp_Z_lo": float(fit["exp_Z_lo"]),
        "exp_Z_hi": float(fit["exp_Z_hi"]),
        "exp_sigma": float(fit["exp_sigma"]),
        "exp_sigma_lo": float(fit["exp_sigma_lo"]),
        "exp_sigma_hi": float(fit["exp_sigma_hi"]),
        "sign_stability_exp_Z_neg": _sign_stability_negative(robust, "exp_Z"),
        "sign_stability_exp_Z_pos": _sign_stability_positive(robust, "exp_Z"),
        "sign_stability_exp_sigma_neg": _sign_stability_negative(robust, "exp_sigma"),
        "sign_stability_exp_sigma_pos": _sign_stability_positive(robust, "exp_sigma"),
    }


def _make_figure(df: pd.DataFrame, out_path: Path) -> None:
    labels = df["pt_profile"].astype(str).tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    ez = df["exp_Z"].to_numpy(dtype=float)
    ez_lo = df["exp_Z_lo"].to_numpy(dtype=float)
    ez_hi = df["exp_Z_hi"].to_numpy(dtype=float)
    axes[0].errorbar(x, ez, yerr=[ez - ez_lo, ez_hi - ez], fmt="o", capsize=4, lw=1.5)
    axes[0].axhline(0.0, color="k", ls="--", lw=1)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("exponent")
    axes[0].set_title(r"$Z$-exponent by PT profile")
    axes[0].grid(alpha=0.25)

    sig_stab = np.maximum(
        df["sign_stability_exp_Z_neg"].to_numpy(dtype=float),
        df["sign_stability_exp_Z_pos"].to_numpy(dtype=float),
    )
    axes[1].bar(x, sig_stab, width=0.55, color=["tab:blue", "tab:orange", "tab:green"][: len(x)])
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("fraction of thresholds")
    axes[1].set_title(r"Sign-consistency of $exp_Z$")
    axes[1].grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _write_audit(audit_path: Path, df: pd.DataFrame) -> None:
    lines = [
        "# Cross-Profile Robustness Audit",
        "",
        "## Setup",
        "- Compared novelty-hunt outputs across PT operator profiles.",
        "- Metric: breakdown-boundary fit and threshold sign-stability.",
        "",
        "## Result Snapshot",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"- `{row['pt_profile']}`: exp_Z={row['exp_Z']:.3f} "
            f"(90% CI [{row['exp_Z_lo']:.3f}, {row['exp_Z_hi']:.3f}]), "
            f"sign-stability(exp_Z<0)={row['sign_stability_exp_Z_neg']:.2f}, "
            f"sign-stability(exp_Z>0)={row['sign_stability_exp_Z_pos']:.2f}"
        )

    sign_consistency = np.maximum(
        df["sign_stability_exp_Z_neg"].to_numpy(dtype=float),
        df["sign_stability_exp_Z_pos"].to_numpy(dtype=float),
    )
    all_negative = bool(np.all(df["exp_Z_hi"].to_numpy(dtype=float) < 0.0))
    all_positive = bool(np.all(df["exp_Z_lo"].to_numpy(dtype=float) > 0.0))
    all_stable = bool(np.all(sign_consistency >= 0.99))
    mixed_signs = bool(np.any(df["exp_Z_hi"].to_numpy(dtype=float) < 0.0) and np.any(df["exp_Z_lo"].to_numpy(dtype=float) > 0.0))
    lines.extend(
        [
            "",
            "## Claim Gate",
            f"- all profiles have exp_Z upper CI < 0: {all_negative}",
            f"- all profiles have exp_Z lower CI > 0: {all_positive}",
            f"- all profiles have threshold sign-stability ~1.0: {all_stable}",
            "",
            "Interpretation:",
            "- If one sign is shared by all profiles and consistency is high, Z-scaling sign is robust against operator-profile choice.",
            "- This strengthens, but does not complete, a novelty-grade claim (still requires realistic operators and literature non-overlap).",
        ]
    )
    if mixed_signs:
        lines.insert(
            len(lines) - 1,
            "- Profile signs differ, so the key result is operator-dependent scaling sign inversion.",
        )
    else:
        lines.insert(
            len(lines) - 1,
            "- Profile signs are aligned in this comparison, supporting profile-robust sign behavior.",
        )
    audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--gaussian-dir", default="outputs/novelty_hunt_gaussian")
    parser.add_argument("--yukawa-dir", default="outputs/novelty_hunt_yukawa")
    parser.add_argument("--output-dir", default="outputs/novelty_operator_robustness")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = (root / args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = [
        (root / args.gaussian_dir).resolve(),
        (root / args.yukawa_dir).resolve(),
    ]
    rows = [_load_profile_run(d) for d in run_dirs]
    df = pd.DataFrame(rows).sort_values("pt_profile").reset_index(drop=True)

    csv_path = out_dir / "profile_comparison.csv"
    fig_path = fig_dir / "z_exponent_by_profile.png"
    audit_path = out_dir / "claim_audit.md"

    df.to_csv(csv_path, index=False)
    _make_figure(df, fig_path)
    _write_audit(audit_path, df)

    summary = {
        "rows": int(len(df)),
        "profiles": df["pt_profile"].tolist(),
        "csv": str(csv_path),
        "figure": str(fig_path),
        "audit": str(audit_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
