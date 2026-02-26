#!/usr/bin/env python3
"""Audit sigma-driven sign transition in Delta kZ (Dirac - Nonrel)."""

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
from hydrogen_edm.pt_profiles import convert_sigma_between_profiles


def _parse_float_list(text: str) -> list[float]:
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
) -> tuple[float, float, float, np.ndarray]:
    p = paired[np.isfinite(paired["ratio"]) & (paired["ratio"] > 0.0)].copy()
    if len(p) < 8:
        nan_arr = np.asarray([float("nan")], dtype=float)
        return float("nan"), float("nan"), float("nan"), nan_arr
    x = np.log10(p["ratio"].to_numpy(float))
    z = np.log10(p["Z"].to_numpy(float))
    sigma = np.log10(p["sigma_gaussian"].to_numpy(float))
    cols = [np.ones(len(x)), z, sigma]
    if p["n_max"].nunique() > 1:
        cols.append(np.log10(p["n_max"].to_numpy(float)))
    A = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(A, x, rcond=None)

    rng = np.random.default_rng(seed)
    k_boot = []
    for _ in range(max(1, int(bootstrap))):
        idx = rng.integers(0, len(x), size=len(x))
        b, *_ = np.linalg.lstsq(A[idx], x[idx], rcond=None)
        k_boot.append(float(b[1]))
    k = np.asarray(k_boot, dtype=float)
    return (
        float(beta[1]),
        float(np.quantile(k, 0.05)),
        float(np.quantile(k, 0.95)),
        k,
    )


def _filter_sigma(df: pd.DataFrame, sigma: float, tol: float = 1e-6) -> pd.DataFrame:
    return df.loc[np.isclose(df["sigma"].to_numpy(float), float(sigma), atol=tol, rtol=0.0)].copy()


def _plot(summary_df: pd.DataFrame, out_path: Path) -> None:
    x = summary_df["sigma_gaussian"].to_numpy(float)
    y = summary_df["delta_mean"].to_numpy(float)
    lo = summary_df["delta_lo_min"].to_numpy(float)
    hi = summary_df["delta_hi_max"].to_numpy(float)
    labels = summary_df["sign_class"].tolist()

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    colors = []
    for s in labels:
        if s == "robust_negative":
            colors.append("tab:blue")
        elif s == "robust_positive":
            colors.append("tab:red")
        else:
            colors.append("tab:gray")
    ax.scatter(x, y, c=colors, s=42, zorder=3)
    ax.vlines(x, lo, hi, colors=colors, alpha=0.7, lw=2)
    ax.plot(x, y, color="0.35", alpha=0.6, lw=1)
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set_xlabel(r"$\sigma_{Gaussian}$")
    ax.set_ylabel(r"$\Delta k_Z$ (Dirac - Nonrel)")
    ax.set_title("Sigma-transition audit for relativistic anomaly")
    ax.grid(alpha=0.25)

    # legend proxies
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:blue", label="robust negative", markersize=7),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:red", label="robust positive", markersize=7),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:gray", label="mixed/indeterminate", markersize=7),
    ]
    ax.legend(handles=handles, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--dirac-gaussian-full-scan", required=True)
    p.add_argument("--dirac-yukawa-rms-full-scan", required=True)
    p.add_argument("--nonrel-gaussian-full-scan", required=True)
    p.add_argument("--nonrel-yukawa-rms-full-scan", required=True)
    p.add_argument("--sigma-gaussian-list", required=True)
    p.add_argument("--thresholds", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--output-dir", default="outputs/sigma_transition_audit")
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
    sigma_list = sorted(_parse_float_list(args.sigma_gaussian_list))
    thresholds = _parse_float_list(args.thresholds)

    sigma_rows = []
    threshold_rows = []
    for si, sigma_g in enumerate(sigma_list):
        sigma_y = float(convert_sigma_between_profiles(float(sigma_g), "gaussian", "yukawa"))
        dg_s = _filter_sigma(d_g, sigma_g)
        dy_s = _filter_sigma(d_y, sigma_y)
        ng_s = _filter_sigma(n_g, sigma_g)
        ny_s = _filter_sigma(n_y, sigma_y)

        deltas = []
        delta_lo = []
        delta_hi = []
        for ti, t in enumerate(thresholds):
            dm_g = breakdown_map_from_scan(dg_s, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
            dm_y = breakdown_map_from_scan(dy_s, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
            dpair = pair_breakdown_maps_rms_matched(dm_g, dm_y)
            kz_d, _, _, boot_d = _fit_kz(dpair, bootstrap=args.bootstrap, seed=args.seed + 1000 * si + 10 * ti)

            nm_g = _map_nonrel(ng_s, t)
            nm_y = _map_nonrel(ny_s, t)
            npair = pair_breakdown_maps_rms_matched(nm_g, nm_y)
            kz_n, _, _, boot_n = _fit_kz(npair, bootstrap=args.bootstrap, seed=args.seed + 5000 + 1000 * si + 10 * ti)

            bd = boot_d[np.isfinite(boot_d)]
            bn = boot_n[np.isfinite(boot_n)]
            if len(bd) > 0 and len(bn) > 0:
                m = min(len(bd), len(bn))
                diff = bd[:m] - bn[:m]
                dlo = float(np.quantile(diff, 0.05))
                dhi = float(np.quantile(diff, 0.95))
            else:
                dlo = float("nan")
                dhi = float("nan")
            dmean = float(kz_d - kz_n) if np.isfinite(kz_d) and np.isfinite(kz_n) else float("nan")
            deltas.append(dmean)
            delta_lo.append(dlo)
            delta_hi.append(dhi)
            threshold_rows.append(
                {
                    "sigma_gaussian": float(sigma_g),
                    "sigma_yukawa": float(sigma_y),
                    "threshold": float(t),
                    "delta": dmean,
                    "delta_lo": dlo,
                    "delta_hi": dhi,
                    "kz_dirac": float(kz_d),
                    "kz_nonrel": float(kz_n),
                }
            )

        delta_mean = float(np.nanmean(deltas))
        dlo_min = float(np.nanmin(delta_lo))
        dhi_max = float(np.nanmax(delta_hi))
        robust_negative = bool(np.isfinite(dhi_max) and (dhi_max < 0.0))
        robust_positive = bool(np.isfinite(dlo_min) and (dlo_min > 0.0))
        if robust_negative:
            sign_class = "robust_negative"
        elif robust_positive:
            sign_class = "robust_positive"
        else:
            sign_class = "mixed"
        sigma_rows.append(
            {
                "sigma_gaussian": float(sigma_g),
                "sigma_yukawa": float(sigma_y),
                "delta_mean": delta_mean,
                "delta_lo_min": dlo_min,
                "delta_hi_max": dhi_max,
                "robust_negative": float(robust_negative),
                "robust_positive": float(robust_positive),
                "sign_class": sign_class,
            }
        )

    sigma_df = pd.DataFrame(sigma_rows).sort_values("sigma_gaussian").reset_index(drop=True)
    thr_df = pd.DataFrame(threshold_rows).sort_values(["sigma_gaussian", "threshold"]).reset_index(drop=True)
    sigma_csv = out_dir / "sigma_summary.csv"
    thr_csv = out_dir / "sigma_threshold_detail.csv"
    sigma_df.to_csv(sigma_csv, index=False)
    thr_df.to_csv(thr_csv, index=False)

    neg = sigma_df[sigma_df["sign_class"] == "robust_negative"]
    pos = sigma_df[sigma_df["sign_class"] == "robust_positive"]
    if not neg.empty and not pos.empty:
        sigma_neg_max = float(neg["sigma_gaussian"].max())
        sigma_pos_min = float(pos["sigma_gaussian"].min())
        ordered = bool(sigma_neg_max < sigma_pos_min)
        width = float(sigma_pos_min - sigma_neg_max) if ordered else float("nan")
    else:
        sigma_neg_max = float("nan")
        sigma_pos_min = float("nan")
        ordered = False
        width = float("nan")

    fig_path = fig_dir / "sigma_transition_delta_kz.png"
    _plot(sigma_df, fig_path)

    gates = {
        "robust_negative_sigma_exists": {
            "value": int(len(neg)),
            "criterion": ">= 1",
            "pass": bool(len(neg) >= 1),
        },
        "robust_positive_sigma_exists": {
            "value": int(len(pos)),
            "criterion": ">= 1",
            "pass": bool(len(pos) >= 1),
        },
        "ordered_sigma_transition": {
            "value": bool(ordered),
            "criterion": "max robust-negative sigma < min robust-positive sigma",
            "pass": bool(ordered),
        },
        "transition_band_not_wide": {
            "value": float(width),
            "criterion": "<= 0.12",
            "pass": bool(np.isfinite(width) and width <= 0.12),
        },
    }
    all_pass = all(v["pass"] for v in gates.values())

    summary = {
        "sigma_list": sigma_list,
        "thresholds": thresholds,
        "transition_band": {
            "sigma_neg_max": sigma_neg_max,
            "sigma_pos_min": sigma_pos_min,
            "width": width,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "sigma_summary": str(sigma_csv),
            "sigma_threshold_detail": str(thr_csv),
            "figure": str(fig_path),
        },
        "note": "sigma-driven sign transition in Delta kZ inside toy model",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Sigma Transition Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        f"- transition band: ({sigma_neg_max}, {sigma_pos_min})",
        "",
        "## Gates",
    ]
    for name, gate in gates.items():
        lines.append(
            f"- `{name}`: {'PASS' if gate['pass'] else 'FAIL'} "
            f"(value={gate['value']}; {gate['criterion']})"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- Robust negative and positive sigma sectors imply regime-dependent sign behavior.",
            "- This is a model-level transition claim, not a fundamental-physics discovery claim.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
