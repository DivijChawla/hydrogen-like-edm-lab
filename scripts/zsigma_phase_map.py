#!/usr/bin/env python3
"""Build a Z-cut vs sigma transition map for Delta kZ sign structure."""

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


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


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
) -> tuple[float, np.ndarray]:
    p = paired[np.isfinite(paired["ratio"]) & (paired["ratio"] > 0.0)].copy()
    if len(p) < 8:
        return float("nan"), np.asarray([float("nan")], dtype=float)
    x = np.log10(p["ratio"].to_numpy(float))
    z = np.log10(p["Z"].to_numpy(float))
    sigma = np.log10(p["sigma_gaussian"].to_numpy(float))
    cols = [np.ones(len(x)), z, sigma]
    if p["n_max"].nunique() > 1:
        cols.append(np.log10(p["n_max"].to_numpy(float)))
    A = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(A, x, rcond=None)

    rng = np.random.default_rng(seed)
    kb = []
    for _ in range(max(1, int(bootstrap))):
        idx = rng.integers(0, len(x), size=len(x))
        b, *_ = np.linalg.lstsq(A[idx], x[idx], rcond=None)
        kb.append(float(b[1]))
    return float(beta[1]), np.asarray(kb, dtype=float)


def _sigma_cross(df: pd.DataFrame) -> float:
    d = df.sort_values("sigma_gaussian")
    x = d["sigma_gaussian"].to_numpy(float)
    y = d["delta_mean"].to_numpy(float)
    for i in range(len(x) - 1):
        if np.isfinite(y[i]) and np.isfinite(y[i + 1]) and y[i] <= 0.0 <= y[i + 1] and y[i + 1] != y[i]:
            w = -y[i] / (y[i + 1] - y[i])
            return float(x[i] + w * (x[i + 1] - x[i]))
    return float("nan")


def _classify_sigma_rows(rows: list[dict[str, float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows).sort_values("sigma_gaussian").reset_index(drop=True)
    sign_class = []
    for _, r in df.iterrows():
        if float(r["delta_hi_max"]) < 0.0:
            sign_class.append("robust_negative")
        elif float(r["delta_lo_min"]) > 0.0:
            sign_class.append("robust_positive")
        else:
            sign_class.append("mixed")
    df["sign_class"] = sign_class
    return df


def _plot_phase(phase_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for label, color in [("baseline", "tab:blue"), ("shifted", "tab:orange")]:
        sub = phase_df[phase_df["dataset"] == label].sort_values("z_cut")
        ax.plot(sub["z_cut"], sub["sigma_cross"], "o-", color=color, label=label)
    ax.set_xlabel("Z cutoff (subset uses Z >= cutoff)")
    ax.set_ylabel(r"estimated $\sigma_c$ from $\Delta k_Z(\sigma)$")
    ax.set_title("Z-dependent sigma transition estimate")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _slope_bootstrap(
    df: pd.DataFrame,
    *,
    n_boot: int = 3000,
    seed: int = 7,
) -> dict[str, float]:
    d = df[np.isfinite(df["z_cut"]) & np.isfinite(df["sigma_cross"])].copy()
    if len(d) < 3:
        return {
            "slope": float("nan"),
            "intercept": float("nan"),
            "slope_lo": float("nan"),
            "slope_hi": float("nan"),
            "intercept_lo": float("nan"),
            "intercept_hi": float("nan"),
            "n_points": float(len(d)),
        }
    x = d["z_cut"].to_numpy(float)
    y = d["sigma_cross"].to_numpy(float)
    b = np.polyfit(x, y, 1)
    rng = np.random.default_rng(seed)
    slopes = []
    intercepts = []
    for _ in range(max(1, n_boot)):
        idx = rng.integers(0, len(x), size=len(x))
        xb = x[idx]
        yb = y[idx]
        if len(np.unique(xb)) < 2:
            continue
        bb = np.polyfit(xb, yb, 1)
        slopes.append(float(bb[0]))
        intercepts.append(float(bb[1]))
    if not slopes:
        slopes = [float("nan")]
        intercepts = [float("nan")]
    s = np.asarray(slopes, dtype=float)
    c = np.asarray(intercepts, dtype=float)
    return {
        "slope": float(b[0]),
        "intercept": float(b[1]),
        "slope_lo": float(np.quantile(s, 0.05)),
        "slope_hi": float(np.quantile(s, 0.95)),
        "intercept_lo": float(np.quantile(c, 0.05)),
        "intercept_hi": float(np.quantile(c, 0.95)),
        "n_points": float(len(d)),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline-dirac-gaussian", required=True)
    p.add_argument("--baseline-dirac-yukawa-rms", required=True)
    p.add_argument("--baseline-nonrel-gaussian", required=True)
    p.add_argument("--baseline-nonrel-yukawa-rms", required=True)
    p.add_argument("--shifted-dirac-gaussian", required=True)
    p.add_argument("--shifted-dirac-yukawa-rms", required=True)
    p.add_argument("--shifted-nonrel-gaussian", required=True)
    p.add_argument("--shifted-nonrel-yukawa-rms", required=True)
    p.add_argument("--sigma-gaussian-list", default="0.10,0.12,0.14,0.16,0.18,0.20,0.24")
    p.add_argument("--thresholds", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    p.add_argument("--z-cuts", default="34,42,50,58,66")
    p.add_argument("--bootstrap", type=int, default=300)
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--output-dir", default="outputs/zsigma_phase_map")
    return p


def _run_dataset(
    *,
    label: str,
    d_g: pd.DataFrame,
    d_y: pd.DataFrame,
    n_g: pd.DataFrame,
    n_y: pd.DataFrame,
    sigma_list: list[float],
    thresholds: list[float],
    z_cuts: list[int],
    bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    phase_rows = []
    detail_rows = []
    for zi, z_cut in enumerate(z_cuts):
        dgz = d_g[d_g["Z"] >= z_cut].copy()
        dyz = d_y[d_y["Z"] >= z_cut].copy()
        ngz = n_g[n_g["Z"] >= z_cut].copy()
        nyz = n_y[n_y["Z"] >= z_cut].copy()
        sigma_rows = []
        for si, sigma_g in enumerate(sigma_list):
            sigma_y = float(convert_sigma_between_profiles(float(sigma_g), "gaussian", "yukawa"))
            dg_s = dgz[np.isclose(dgz["sigma"].to_numpy(float), sigma_g, atol=1e-6, rtol=0.0)].copy()
            dy_s = dyz[np.isclose(dyz["sigma"].to_numpy(float), sigma_y, atol=1e-6, rtol=0.0)].copy()
            ng_s = ngz[np.isclose(ngz["sigma"].to_numpy(float), sigma_g, atol=1e-6, rtol=0.0)].copy()
            ny_s = nyz[np.isclose(nyz["sigma"].to_numpy(float), sigma_y, atol=1e-6, rtol=0.0)].copy()
            d_mean_list = []
            d_lo_list = []
            d_hi_list = []
            for ti, t in enumerate(thresholds):
                dm_g = breakdown_map_from_scan(dg_s, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
                dm_y = breakdown_map_from_scan(dy_s, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
                dpair = pair_breakdown_maps_rms_matched(dm_g, dm_y)
                kz_d, boot_d = _fit_kz(dpair, bootstrap=bootstrap, seed=seed + 10000 * zi + 100 * si + ti)

                nm_g = _map_nonrel(ng_s, t)
                nm_y = _map_nonrel(ny_s, t)
                npair = pair_breakdown_maps_rms_matched(nm_g, nm_y)
                kz_n, boot_n = _fit_kz(npair, bootstrap=bootstrap, seed=seed + 500000 + 10000 * zi + 100 * si + ti)

                delta = float(kz_d - kz_n) if np.isfinite(kz_d) and np.isfinite(kz_n) else float("nan")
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
                d_mean_list.append(delta)
                d_lo_list.append(dlo)
                d_hi_list.append(dhi)
                detail_rows.append(
                    {
                        "dataset": label,
                        "z_cut": int(z_cut),
                        "sigma_gaussian": float(sigma_g),
                        "sigma_yukawa": float(sigma_y),
                        "threshold": float(t),
                        "delta": delta,
                        "delta_lo": dlo,
                        "delta_hi": dhi,
                    }
                )
            sigma_rows.append(
                {
                    "dataset": label,
                    "z_cut": int(z_cut),
                    "sigma_gaussian": float(sigma_g),
                    "sigma_yukawa": float(sigma_y),
                    "delta_mean": float(np.nanmean(d_mean_list)),
                    "delta_lo_min": float(np.nanmin(d_lo_list)),
                    "delta_hi_max": float(np.nanmax(d_hi_list)),
                }
            )
        sdf = _classify_sigma_rows(sigma_rows)
        neg = sdf[sdf["sign_class"] == "robust_negative"]
        pos = sdf[sdf["sign_class"] == "robust_positive"]
        sigma_neg_max = float(neg["sigma_gaussian"].max()) if not neg.empty else float("nan")
        sigma_pos_min = float(pos["sigma_gaussian"].min()) if not pos.empty else float("nan")
        ordered = bool(np.isfinite(sigma_neg_max) and np.isfinite(sigma_pos_min) and sigma_neg_max < sigma_pos_min)
        width = float(sigma_pos_min - sigma_neg_max) if ordered else float("nan")
        phase_rows.append(
            {
                "dataset": label,
                "z_cut": int(z_cut),
                "sigma_cross": _sigma_cross(sdf),
                "sigma_neg_max": sigma_neg_max,
                "sigma_pos_min": sigma_pos_min,
                "transition_width": width,
                "ordered_transition": float(ordered),
                "n_robust_negative": int(len(neg)),
                "n_robust_positive": int(len(pos)),
            }
        )
    return pd.DataFrame(phase_rows), pd.DataFrame(detail_rows)


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    sigma_list = _parse_float_list(args.sigma_gaussian_list)
    thresholds = _parse_float_list(args.thresholds)
    z_cuts = _parse_int_list(args.z_cuts)

    phase_base, detail_base = _run_dataset(
        label="baseline",
        d_g=pd.read_csv(Path(args.baseline_dirac_gaussian).resolve()),
        d_y=pd.read_csv(Path(args.baseline_dirac_yukawa_rms).resolve()),
        n_g=pd.read_csv(Path(args.baseline_nonrel_gaussian).resolve()),
        n_y=pd.read_csv(Path(args.baseline_nonrel_yukawa_rms).resolve()),
        sigma_list=sigma_list,
        thresholds=thresholds,
        z_cuts=z_cuts,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    phase_shift, detail_shift = _run_dataset(
        label="shifted",
        d_g=pd.read_csv(Path(args.shifted_dirac_gaussian).resolve()),
        d_y=pd.read_csv(Path(args.shifted_dirac_yukawa_rms).resolve()),
        n_g=pd.read_csv(Path(args.shifted_nonrel_gaussian).resolve()),
        n_y=pd.read_csv(Path(args.shifted_nonrel_yukawa_rms).resolve()),
        sigma_list=sigma_list,
        thresholds=thresholds,
        z_cuts=z_cuts,
        bootstrap=args.bootstrap,
        seed=args.seed + 900000,
    )

    phase_df = pd.concat([phase_base, phase_shift], ignore_index=True).sort_values(["dataset", "z_cut"])
    detail_df = pd.concat([detail_base, detail_shift], ignore_index=True).sort_values(
        ["dataset", "z_cut", "sigma_gaussian", "threshold"]
    )

    phase_csv = out_dir / "phase_summary.csv"
    detail_csv = out_dir / "phase_detail.csv"
    phase_df.to_csv(phase_csv, index=False)
    detail_df.to_csv(detail_csv, index=False)

    fig_path = fig_dir / "zsigma_phase_map.png"
    _plot_phase(phase_df, fig_path)

    base_fit = _slope_bootstrap(phase_df[phase_df["dataset"] == "baseline"], n_boot=2500, seed=args.seed + 33)
    shift_fit = _slope_bootstrap(phase_df[phase_df["dataset"] == "shifted"], n_boot=2500, seed=args.seed + 77)

    slope_delta = float(base_fit["slope"] - shift_fit["slope"])
    gates = {
        "baseline_slope_negative": {
            "value": float(base_fit["slope_hi"]),
            "criterion": "< 0",
            "pass": bool(np.isfinite(base_fit["slope_hi"]) and base_fit["slope_hi"] < 0.0),
        },
        "shifted_slope_negative": {
            "value": float(shift_fit["slope_hi"]),
            "criterion": "< 0",
            "pass": bool(np.isfinite(shift_fit["slope_hi"]) and shift_fit["slope_hi"] < 0.0),
        },
        "slope_consistency_across_designs": {
            "value": slope_delta,
            "criterion": "|delta slope| < 1.5e-4",
            "pass": bool(np.isfinite(slope_delta) and abs(slope_delta) < 1.5e-4),
        },
    }
    all_pass = all(g["pass"] for g in gates.values())

    summary = {
        "z_cuts": z_cuts,
        "sigma_list": sigma_list,
        "thresholds": thresholds,
        "phase_fit": {
            "baseline": base_fit,
            "shifted": shift_fit,
            "slope_delta": slope_delta,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "phase_summary": str(phase_csv),
            "phase_detail": str(detail_csv),
            "figure": str(fig_path),
        },
        "note": "sigma transition estimate as a function of Z cutoff",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Z-Sigma Phase Map Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Slope fits",
        f"- baseline slope: {base_fit['slope']:.6e} [{base_fit['slope_lo']:.6e}, {base_fit['slope_hi']:.6e}]",
        f"- shifted slope: {shift_fit['slope']:.6e} [{shift_fit['slope_lo']:.6e}, {shift_fit['slope_hi']:.6e}]",
        f"- slope delta: {slope_delta:.6e}",
        "",
        "## Gates",
    ]
    for name, gate in gates.items():
        lines.append(
            f"- `{name}`: {'PASS' if gate['pass'] else 'FAIL'} "
            f"(value={gate['value']}; {gate['criterion']})"
        )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
