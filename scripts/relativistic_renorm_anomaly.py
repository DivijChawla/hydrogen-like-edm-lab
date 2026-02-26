#!/usr/bin/env python3
"""Audit a relativistic-only profile-renormalization exponent anomaly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.collapse import pair_breakdown_maps_rms_matched
from hydrogen_edm.crossover import breakdown_map_from_scan


def _parse_thresholds(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _map_nonrel(full_scan: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for (z, sigma, nmax), grp in full_scan.groupby(["Z", "sigma", "n_max"], as_index=False):
        ok = grp.loc[grp["rel_method_gap"] <= threshold, "g_pt"]
        rows.append(
            {
                "Z": float(z),
                "sigma": float(sigma),
                "n_max": float(nmax),
                "g_breakdown": float(ok.max()) if not ok.empty else float("nan"),
                "threshold": float(threshold),
            }
        )
    return pd.DataFrame(rows)


def _fit_kz(
    paired: pd.DataFrame,
    *,
    bootstrap: int,
    seed: int,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    p = paired[np.isfinite(paired["ratio"]) & (paired["ratio"] > 0.0)].copy()
    x = np.log10(p["ratio"].to_numpy(float))
    z = np.log10(p["Z"].to_numpy(float))
    if "sigma_gaussian" in p.columns:
        sigma = np.log10(p["sigma_gaussian"].to_numpy(float))
    else:
        sigma = np.log10(p["sigma"].to_numpy(float))
    nmax = np.log10(p["n_max"].to_numpy(float))
    A = np.column_stack([np.ones(len(x)), z, sigma, nmax])
    beta, *_ = np.linalg.lstsq(A, x, rcond=None)
    resid = x - A @ beta

    rng = np.random.default_rng(seed)
    k_boot = []
    for _ in range(max(1, bootstrap)):
        idx = rng.integers(0, len(x), size=len(x))
        b, *_ = np.linalg.lstsq(A[idx], x[idx], rcond=None)
        k_boot.append(b[1])
    k_boot_arr = np.asarray(k_boot, dtype=float)
    return (
        float(beta[1]),
        float(np.quantile(k_boot_arr, 0.05)),
        float(np.quantile(k_boot_arr, 0.95)),
        k_boot_arr,
        resid,
    )


def _plot(df: pd.DataFrame, out_path: Path) -> None:
    t = df["threshold"].to_numpy(float)
    td = df["kz_dirac"].to_numpy(float)
    td_lo = df["kz_dirac_lo"].to_numpy(float)
    td_hi = df["kz_dirac_hi"].to_numpy(float)
    tn = df["kz_nonrel"].to_numpy(float)
    tn_lo = df["kz_nonrel_lo"].to_numpy(float)
    tn_hi = df["kz_nonrel_hi"].to_numpy(float)
    dd = df["delta"].to_numpy(float)
    dd_lo = df["delta_lo"].to_numpy(float)
    dd_hi = df["delta_hi"].to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    axes[0].semilogx(t, td, "o-", label="Dirac-SPS", color="tab:blue")
    axes[0].fill_between(t, td_lo, td_hi, alpha=0.2, color="tab:blue")
    axes[0].semilogx(t, tn, "o-", label="Nonrel", color="tab:orange")
    axes[0].fill_between(t, tn_lo, tn_hi, alpha=0.2, color="tab:orange")
    axes[0].axhline(0.0, color="k", ls="--", lw=1)
    axes[0].set_xlabel("gap threshold")
    axes[0].set_ylabel(r"$k_Z$ in $\log_{10}(R)=k_Z\log_{10}Z+\dots$")
    axes[0].set_title("Profile-ratio Z exponent by framework")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend(frameon=False)

    axes[1].semilogx(t, dd, "o-", color="tab:red")
    axes[1].fill_between(t, dd_lo, dd_hi, alpha=0.2, color="tab:red")
    axes[1].axhline(0.0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("gap threshold")
    axes[1].set_ylabel(r"$\Delta k_Z = k_Z^{Dirac} - k_Z^{Nonrel}$")
    axes[1].set_title("Relativistic anomaly signal")
    axes[1].grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--dirac-gaussian-full-scan", required=True)
    p.add_argument("--dirac-yukawa-rms-full-scan", required=True)
    p.add_argument("--nonrel-gaussian-full-scan", required=True)
    p.add_argument("--nonrel-yukawa-rms-full-scan", required=True)
    p.add_argument("--thresholds", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    p.add_argument("--bootstrap", type=int, default=700)
    p.add_argument("--output-dir", default="outputs/relativistic_renorm_anomaly")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    d_g = pd.read_csv(Path(args.dirac_gaussian_full_scan).resolve())
    d_y = pd.read_csv(Path(args.dirac_yukawa_rms_full_scan).resolve())
    n_g = pd.read_csv(Path(args.nonrel_gaussian_full_scan).resolve())
    n_y = pd.read_csv(Path(args.nonrel_yukawa_rms_full_scan).resolve())
    thresholds = _parse_thresholds(args.thresholds)

    rows = []
    for i, t in enumerate(thresholds):
        dm_g = breakdown_map_from_scan(d_g, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
        dm_y = breakdown_map_from_scan(d_y, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
        dp = pair_breakdown_maps_rms_matched(dm_g, dm_y)
        kz_d, kz_d_lo, kz_d_hi, boot_d, resid_d = _fit_kz(dp, bootstrap=args.bootstrap, seed=101 + i)

        nm_g = _map_nonrel(n_g, t)
        nm_y = _map_nonrel(n_y, t)
        npair = pair_breakdown_maps_rms_matched(nm_g, nm_y)
        kz_n, kz_n_lo, kz_n_hi, boot_n, resid_n = _fit_kz(npair, bootstrap=args.bootstrap, seed=701 + i)

        b = min(len(boot_d), len(boot_n))
        diff = boot_d[:b] - boot_n[:b]
        rows.append(
            {
                "threshold": t,
                "kz_dirac": kz_d,
                "kz_dirac_lo": kz_d_lo,
                "kz_dirac_hi": kz_d_hi,
                "kz_nonrel": kz_n,
                "kz_nonrel_lo": kz_n_lo,
                "kz_nonrel_hi": kz_n_hi,
                "delta": kz_d - kz_n,
                "delta_lo": float(np.quantile(diff, 0.05)),
                "delta_hi": float(np.quantile(diff, 0.95)),
                "std_res_dirac": float(np.std(resid_d)),
                "std_res_nonrel": float(np.std(resid_n)),
            }
        )

    df = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    table_csv = out_dir / "threshold_table.csv"
    df.to_csv(table_csv, index=False)

    kz_dirac_span = float(df["kz_dirac"].max() - df["kz_dirac"].min())
    kz_nonrel_abs_max = float(np.max(np.abs(df["kz_nonrel"])))
    delta_min = float(df["delta"].min())
    delta_hi_max = float(df["delta_hi"].max())

    gates = {
        "dirac_kz_is_negative": {
            "value": float(df["kz_dirac_hi"].max()),
            "criterion": "< -0.20",
            "pass": bool(df["kz_dirac_hi"].max() < -0.20),
        },
        "dirac_kz_stability": {
            "value": kz_dirac_span,
            "criterion": "< 0.10",
            "pass": bool(kz_dirac_span < 0.10),
        },
        "nonrel_kz_near_zero": {
            "value": kz_nonrel_abs_max,
            "criterion": "< 0.12",
            "pass": bool(kz_nonrel_abs_max < 0.12),
        },
        "delta_is_consistently_negative": {
            "value": delta_hi_max,
            "criterion": "< -0.15",
            "pass": bool(delta_hi_max < -0.15),
        },
    }
    all_pass = all(v["pass"] for v in gates.values())

    fig_path = fig_dir / "renorm_anomaly_threshold_scan.png"
    _plot(df, fig_path)

    summary = {
        "thresholds": thresholds,
        "metrics": {
            "kz_dirac_mean": float(df["kz_dirac"].mean()),
            "kz_nonrel_mean": float(df["kz_nonrel"].mean()),
            "delta_mean": float(df["delta"].mean()),
            "kz_dirac_span": kz_dirac_span,
            "kz_nonrel_abs_max": kz_nonrel_abs_max,
            "delta_min": delta_min,
            "delta_hi_max": delta_hi_max,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "threshold_table": str(table_csv),
            "figure": str(fig_path),
        },
        "note": "tests whether a negative Z-renormalization exponent emerges only in relativistic Dirac-SPS scans",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Relativistic Renormalization Anomaly Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Key numbers",
        f"- mean kZ (Dirac): {summary['metrics']['kz_dirac_mean']:.3f}",
        f"- mean kZ (Nonrel): {summary['metrics']['kz_nonrel_mean']:.3f}",
        f"- mean delta: {summary['metrics']['delta_mean']:.3f}",
        "",
        "## Gates",
    ]
    for name, gate in gates.items():
        lines.append(
            f"- `{name}`: {'PASS' if gate['pass'] else 'FAIL'} "
            f"(value={float(gate['value']):.6e}; {gate['criterion']})"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- A stable negative renormalization exponent in Dirac scans with near-zero nonrel counterpart indicates a relativistic-only anomaly signal.",
            "- This is still model-level evidence; it is not by itself a full fundamental-physics discovery.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
