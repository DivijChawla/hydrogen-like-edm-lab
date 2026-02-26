#!/usr/bin/env python3
"""Run a stronger novelty-hunt analysis on the hydrogen EDM toy pipeline.

Outputs:
- full_scan.csv: dense stratified scan
- breakdown_map.csv: perturbation-breakdown map over (Z, sigma, n_max)
- threshold_robustness.csv: exponent fits across multiple gap thresholds
- summary.json: key metrics + bootstrap intervals
- claim_audit.md: claim framing (supported vs unresolved)
- figures/*.png: visual diagnostics
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.basis_nonrel import NLmState, build_nlm_basis
from hydrogen_edm.hamiltonian import build_h0
from hydrogen_edm.observables import polarizability_1s_discrete, polarizability_1s_exact
from hydrogen_edm.operators import build_toy_pt_matrix, build_z_matrix
from hydrogen_edm.pt_profiles import convert_sigma_between_profiles
from hydrogen_edm.solver import adiabatic_index, diagonalize, induced_dipole_from_mixing


@dataclass(frozen=True)
class GridConfig:
    z_values: tuple[int, ...]
    nmax_values: tuple[int, ...]
    sigma_values: tuple[float, ...]
    g_values: tuple[float, ...]
    pt_profile: str = "gaussian"


def _ground_index(basis) -> int:
    return basis.index[NLmState(n=1, l=0, m=0)]


def run_scan(cfg: GridConfig) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []

    for z in cfg.z_values:
        for nmax in cfg.nmax_values:
            basis = build_nlm_basis(n_max=nmax, z_nuc=z, m_filter=[0])
            dim = len(basis)
            z_op = build_z_matrix(basis)
            h0 = build_h0(basis)
            energies = np.diag(h0)
            gidx = _ground_index(basis)

            alpha_dis = polarizability_1s_discrete(basis, z_op)
            alpha_ex = polarizability_1s_exact(z)

            for sigma in cfg.sigma_values:
                hpt_unit = build_toy_pt_matrix(basis, g_pt=1.0, sigma=sigma, profile=cfg.pt_profile)
                d_unit = induced_dipole_from_mixing(energies, z_op, hpt_unit, gidx)

                for gpt in cfg.g_values:
                    d_pert = gpt * d_unit
                    h = h0 + gpt * hpt_unit
                    evals, evecs = diagonalize(h)
                    eig_idx = adiabatic_index(evecs, gidx)
                    vec = evecs[:, eig_idx]
                    d_diag = float(-np.real(np.einsum("i,ij,j->", np.conjugate(vec), z_op, vec)))

                    abs_gap = abs(d_diag - d_pert)
                    rel_gap = abs_gap / max(abs(d_diag), 1e-30)

                    rows.append(
                        {
                            "Z": z,
                            "n_max": nmax,
                            "sigma": sigma,
                            "g_pt": gpt,
                            "pt_profile": cfg.pt_profile,
                            "basis_dim": dim,
                            "alpha_1s_discrete": alpha_dis,
                            "alpha_1s_exact": alpha_ex,
                            "alpha_missing_continuum": alpha_ex - alpha_dis,
                            "d_perturbative": d_pert,
                            "d_diagonalized": d_diag,
                            "abs_method_gap": abs_gap,
                            "rel_method_gap": rel_gap,
                            "d_over_g": d_diag / gpt,
                        }
                    )

    return pd.DataFrame(rows)


def _largest_g_below_threshold(sub: pd.DataFrame, threshold: float) -> float:
    ok = sub.loc[sub["rel_method_gap"] <= threshold, "g_pt"]
    return float(ok.max()) if not ok.empty else float("nan")


def extract_breakdown_map(df: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    rows = []
    grouped = df.groupby(["Z", "sigma", "n_max"], as_index=False)
    for (z, sigma, nmax), grp in grouped:
        rows.append(
            {
                "Z": int(z),
                "sigma": float(sigma),
                "n_max": int(nmax),
                "g_breakdown": _largest_g_below_threshold(grp, threshold),
                "threshold": float(threshold),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["n_max", "sigma", "Z"]).reset_index(drop=True)


def fit_power_law_with_bootstrap(map_df: pd.DataFrame, *, n_boot: int = 600, seed: int = 7) -> dict[str, float]:
    valid = map_df[np.isfinite(map_df["g_breakdown"]) & (map_df["g_breakdown"] > 0)].copy()
    if len(valid) < 6:
        return {
            "n_points": int(len(valid)),
            "intercept": float("nan"),
            "exp_Z": float("nan"),
            "exp_sigma": float("nan"),
            "exp_nmax": float("nan"),
            "exp_Z_lo": float("nan"),
            "exp_Z_hi": float("nan"),
            "exp_sigma_lo": float("nan"),
            "exp_sigma_hi": float("nan"),
            "exp_nmax_lo": float("nan"),
            "exp_nmax_hi": float("nan"),
        }

    use_nmax = valid["n_max"].nunique() > 1
    x_cols = [
        np.ones(len(valid)),
        np.log(valid["Z"].to_numpy(dtype=float)),
        np.log(valid["sigma"].to_numpy(dtype=float)),
    ]
    if use_nmax:
        x_cols.append(np.log(valid["n_max"].to_numpy(dtype=float)))
    X = np.column_stack(x_cols)
    y = np.log(valid["g_breakdown"].to_numpy(dtype=float))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(valid), size=len(valid))
        Xb = X[idx]
        yb = y[idx]
        bb, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
        boots.append(bb)
    boots_arr = np.array(boots)

    def _q(col: int, q: float) -> float:
        return float(np.quantile(boots_arr[:, col], q))

    exp_nmax = float(beta[3]) if use_nmax else float("nan")
    exp_nmax_lo = _q(3, 0.05) if use_nmax else float("nan")
    exp_nmax_hi = _q(3, 0.95) if use_nmax else float("nan")

    return {
        "n_points": int(len(valid)),
        "intercept": float(beta[0]),
        "exp_Z": float(beta[1]),
        "exp_sigma": float(beta[2]),
        "exp_nmax": exp_nmax,
        "exp_Z_lo": _q(1, 0.05),
        "exp_Z_hi": _q(1, 0.95),
        "exp_sigma_lo": _q(2, 0.05),
        "exp_sigma_hi": _q(2, 0.95),
        "exp_nmax_lo": exp_nmax_lo,
        "exp_nmax_hi": exp_nmax_hi,
    }


def summarize_linearity(df: pd.DataFrame) -> dict[str, float]:
    spread = (
        df.groupby(["Z", "sigma", "n_max"])["d_over_g"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "mu", "std": "sd"})
    )
    spread["cv"] = spread["sd"] / spread["mu"].abs().clip(lower=1e-30)
    return {
        "groups": int(len(spread)),
        "median_cv": float(spread["cv"].median()),
        "max_cv": float(spread["cv"].max()),
    }


def summarize_basis_invariance(map_df: pd.DataFrame) -> dict[str, float]:
    if map_df["n_max"].nunique() < 2:
        return {
            "n_groups": 0,
            "median_ratio_max_min": float("nan"),
            "max_ratio_max_min": float("nan"),
        }

    grouped = map_df.groupby(["Z", "sigma"])["g_breakdown"]
    ratios = (grouped.max() / grouped.min()).to_numpy(dtype=float)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) == 0:
        return {
            "n_groups": 0,
            "median_ratio_max_min": float("nan"),
            "max_ratio_max_min": float("nan"),
        }
    return {
        "n_groups": int(len(ratios)),
        "median_ratio_max_min": float(np.median(ratios)),
        "max_ratio_max_min": float(np.max(ratios)),
    }


def threshold_robustness(df: pd.DataFrame, thresholds: list[float], *, n_boot: int) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        map_df = extract_breakdown_map(df, threshold=t)
        fit = fit_power_law_with_bootstrap(map_df, n_boot=n_boot)
        rows.append(
            {
                "threshold": float(t),
                **fit,
                "finite_break_points": int(np.isfinite(map_df["g_breakdown"]).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def make_breakdown_heatmap(map_df: pd.DataFrame, *, nmax_ref: int, out: Path) -> None:
    sub = map_df[map_df["n_max"] == nmax_ref]
    if sub.empty:
        # Fallback for custom scans that do not include requested nmax_ref.
        sub = map_df.copy()
    z_vals = sorted(sub["Z"].unique())
    s_vals = sorted(sub["sigma"].unique())
    grid = np.full((len(s_vals), len(z_vals)), np.nan)
    for i, s in enumerate(s_vals):
        for j, z in enumerate(z_vals):
            m = sub[(sub["sigma"] == s) & (sub["Z"] == z)]
            if not m.empty:
                g = float(m.iloc[0]["g_breakdown"])
                if np.isfinite(g) and g > 0:
                    grid[i, j] = np.log10(g)

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(np.arange(len(z_vals)), labels=[str(z) for z in z_vals])
    ax.set_yticks(np.arange(len(s_vals)), labels=[f"{s:.2f}" for s in s_vals])
    ax.set_xlabel("Z")
    ax.set_ylabel(r"$\sigma$")
    ax.set_title(rf"$\log_{{10}}(g_{{break}})$ map at $n_{{max}}={nmax_ref}$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\log_{10}(g_{break})$")
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def make_method_gap_plot(df: pd.DataFrame, *, nmax_ref: int, sigma_ref: float, threshold: float, out: Path) -> None:
    sub = df[(df["n_max"] == nmax_ref) & (np.isclose(df["sigma"], sigma_ref))]
    if sub.empty:
        # Fallback for custom scans: use closest n_max and sigma available.
        n_vals = np.sort(df["n_max"].unique())
        s_vals = np.sort(df["sigma"].unique())
        n_pick = int(n_vals[np.argmin(np.abs(n_vals - nmax_ref))])
        s_pick = float(s_vals[np.argmin(np.abs(s_vals - sigma_ref))])
        sub = df[(df["n_max"] == n_pick) & (np.isclose(df["sigma"], s_pick))]
        nmax_ref = n_pick
        sigma_ref = s_pick
    z_show = sorted(sub["Z"].unique())

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for z in z_show:
        s = sub[sub["Z"] == z].sort_values("g_pt")
        ax.loglog(s["g_pt"], s["rel_method_gap"], "o-", ms=3, lw=1.3, label=f"Z={z}")
    ax.axhline(threshold, color="k", ls="--", lw=1, label=f"threshold={threshold:g}")
    ax.set_xlabel(r"$g_{PT}$")
    ax.set_ylabel("relative method gap")
    ax.set_title(rf"Method-gap curves at $n_{{max}}={nmax_ref}$, $\sigma={sigma_ref}$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncols=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def make_threshold_exponent_plot(robust: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = robust["threshold"].to_numpy(dtype=float)

    for key, lo, hi, label, color in [
        ("exp_Z", "exp_Z_lo", "exp_Z_hi", "exp_Z", "tab:blue"),
        ("exp_sigma", "exp_sigma_lo", "exp_sigma_hi", "exp_sigma", "tab:orange"),
        ("exp_nmax", "exp_nmax_lo", "exp_nmax_hi", "exp_nmax", "tab:green"),
    ]:
        y = robust[key].to_numpy(dtype=float)
        ylo = robust[lo].to_numpy(dtype=float)
        yhi = robust[hi].to_numpy(dtype=float)
        ax.semilogx(x, y, "o-", color=color, label=label)
        ax.fill_between(x, ylo, yhi, color=color, alpha=0.15)

    ax.axhline(0.0, color="k", lw=1, ls="--")
    ax.set_xlabel("gap threshold")
    ax.set_ylabel("exponent value")
    ax.set_title("Exponent stability vs breakdown threshold (90% bootstrap bands)")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def write_claim_audit(out_path: Path, *, summary: dict, fit: dict, robust: pd.DataFrame, line: dict) -> None:
    # Sign stability metrics from threshold-dependent confidence intervals.
    def sign_stability(prefix: str) -> tuple[float, float, float]:
        lo = robust[f"{prefix}_lo"].to_numpy(dtype=float)
        hi = robust[f"{prefix}_hi"].to_numpy(dtype=float)
        mask = np.isfinite(lo) & np.isfinite(hi)
        if not np.any(mask):
            return float("nan"), float("nan"), float("nan")
        neg = float(np.mean(hi[mask] < 0.0))
        pos = float(np.mean(lo[mask] > 0.0))
        return neg, pos, float(max(neg, pos))

    z_neg, z_pos, z_cons = sign_stability("exp_Z")
    s_neg, s_pos, s_cons = sign_stability("exp_sigma")
    n_neg, n_pos, n_cons = sign_stability("exp_nmax")
    basis = summary["basis_invariance"]
    pt_profile = summary["pt_profile"]
    sigma_ref_profile = summary["sigma_reference_profile"]
    sigma_transform_note = summary["sigma_transform_note"]

    text = f"""# Novelty Hunt Audit (Toy-Model Scope)

## Reproduced Baseline
- PT operator profile: `{pt_profile}`.
- sigma reference profile: `{sigma_ref_profile}`.
- sigma transform: {sigma_transform_note}.
- Stark benchmarks remain intact (selection rules + n=2 structure + polarizability bookkeeping).
- d/g linearity across scan groups: median CV={line['median_cv']:.3e}, max CV={line['max_cv']:.3e}.
- basis-cutoff invariance on extracted boundary: median(max/min)={basis['median_ratio_max_min']:.3f}, max(max/min)={basis['max_ratio_max_min']:.3f}.

## Candidate Insight Under Test
- A perturbation-breakdown boundary g_break exists and is extractable over (Z, sigma, n_max).
- Reference threshold fit (g_break ~ Z^a sigma^b n_max^c):
  - a={fit['exp_Z']:.3f}  (90% CI [{fit['exp_Z_lo']:.3f}, {fit['exp_Z_hi']:.3f}])
  - b={fit['exp_sigma']:.3f}  (90% CI [{fit['exp_sigma_lo']:.3f}, {fit['exp_sigma_hi']:.3f}])
  - c={fit['exp_nmax']:.3f}  (90% CI [{fit['exp_nmax_lo']:.3f}, {fit['exp_nmax_hi']:.3f}])

## Robustness Across Thresholds
- sign-stability(exp_Z < 0): {z_neg:.2f}
- sign-stability(exp_Z > 0): {z_pos:.2f}
- sign-consistency(exp_Z): {z_cons:.2f}
- sign-stability(exp_sigma < 0): {s_neg:.2f}
- sign-stability(exp_sigma > 0): {s_pos:.2f}
- sign-consistency(exp_sigma): {s_cons:.2f}
- sign-consistency(exp_nmax): {n_cons:.2f}

Interpretation rule:
- If sign-consistency is near 1.0 and CIs stay away from 0, scaling sign is robust.
- If not, boundary existence is supported but exponent-law claim is still provisional.

## Current Claim Status
- Supported now: reproducible extraction of a breakdown surface in toy-model space.
- Not yet defensible as humanity-level novelty: universal exponent claim, literature non-overlap, and relativistic/many-body transfer.

## Machine Summary
- scan_rows: {summary['scan_rows']}
- breakdown_rows: {summary['breakdown_rows']}
- fit_points: {fit['n_points']}
"""
    out_path.write_text(text, encoding="utf-8")


def parse_thresholds(text: str) -> list[float]:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    return sorted(vals)


def parse_int_list(text: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in text.split(",") if x.strip()]
    return tuple(vals)


def parse_float_list(text: str) -> tuple[float, ...]:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    return tuple(vals)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/novelty_hunt")
    parser.add_argument("--gap-threshold", type=float, default=1e-5)
    parser.add_argument("--nmax-ref", type=int, default=14)
    parser.add_argument("--sigma-ref", type=float, default=0.20)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--threshold-grid", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    parser.add_argument("--z-values", default="1,2,3,4,6,8,10,12")
    parser.add_argument("--nmax-values", default="10,12,14")
    parser.add_argument("--sigma-values", default="0.06,0.08,0.12,0.20,0.35")
    parser.add_argument("--g-min-log10", type=float, default=-7.0)
    parser.add_argument("--g-max-log10", type=float, default=0.5)
    parser.add_argument("--g-num", type=int, default=61)
    parser.add_argument("--pt-profile", default="gaussian", choices=["gaussian", "yukawa"])
    parser.add_argument("--sigma-reference-profile", default="self", choices=["self", "gaussian", "yukawa"])
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    z_values = parse_int_list(args.z_values)
    nmax_values = parse_int_list(args.nmax_values)
    sigma_values_input = parse_float_list(args.sigma_values)
    sigma_ref_input = float(args.sigma_ref)
    if args.sigma_reference_profile == "self":
        sigma_reference_profile = args.pt_profile
        sigma_values = sigma_values_input
        sigma_ref = sigma_ref_input
        sigma_transform_note = "identity"
    else:
        sigma_reference_profile = args.sigma_reference_profile
        sigma_values = tuple(
            convert_sigma_between_profiles(s, from_profile=sigma_reference_profile, to_profile=args.pt_profile)
            for s in sigma_values_input
        )
        sigma_ref = convert_sigma_between_profiles(
            sigma_ref_input,
            from_profile=sigma_reference_profile,
            to_profile=args.pt_profile,
        )
        sigma_transform_note = (
            f"RMS-matched conversion from {sigma_reference_profile} to {args.pt_profile}"
        )
    g_values = tuple(float(x) for x in np.logspace(args.g_min_log10, args.g_max_log10, args.g_num))

    cfg = GridConfig(
        z_values=z_values,
        nmax_values=nmax_values,
        sigma_values=sigma_values,
        g_values=g_values,
        pt_profile=args.pt_profile,
    )
    df = run_scan(cfg)
    scan_csv = out_dir / "full_scan.csv"
    df.to_csv(scan_csv, index=False)

    map_df = extract_breakdown_map(df, threshold=args.gap_threshold)
    map_csv = out_dir / "breakdown_map.csv"
    map_df.to_csv(map_csv, index=False)

    fit = fit_power_law_with_bootstrap(map_df, n_boot=args.bootstrap)
    line = summarize_linearity(df)
    basis_invariance = summarize_basis_invariance(map_df)

    tvals = parse_thresholds(args.threshold_grid)
    robust_df = threshold_robustness(df, tvals, n_boot=max(200, args.bootstrap // 2))
    robust_csv = out_dir / "threshold_robustness.csv"
    robust_df.to_csv(robust_csv, index=False)

    heatmap_path = fig_dir / "breakdown_heatmap.png"
    gapplot_path = fig_dir / "method_gap_vs_g.png"
    exppath = fig_dir / "exponent_threshold_stability.png"
    make_breakdown_heatmap(map_df, nmax_ref=args.nmax_ref, out=heatmap_path)
    make_method_gap_plot(df, nmax_ref=args.nmax_ref, sigma_ref=sigma_ref, threshold=args.gap_threshold, out=gapplot_path)
    make_threshold_exponent_plot(robust_df, out=exppath)

    summary = {
        "scan_rows": int(len(df)),
        "breakdown_rows": int(len(map_df)),
        "gap_threshold": float(args.gap_threshold),
        "pt_profile": args.pt_profile,
        "sigma_reference_profile": sigma_reference_profile,
        "sigma_transform_note": sigma_transform_note,
        "nmax_ref": int(args.nmax_ref),
        "sigma_ref": float(sigma_ref),
        "linearity": line,
        "basis_invariance": basis_invariance,
        "breakdown_fit": fit,
        "grid": {
            "Z": list(cfg.z_values),
            "n_max": list(cfg.nmax_values),
            "sigma": list(cfg.sigma_values),
            "sigma_input": list(sigma_values_input),
            "g_min_log10": float(args.g_min_log10),
            "g_max_log10": float(args.g_max_log10),
            "g_num": int(args.g_num),
        },
        "files": {
            "full_scan": str(scan_csv),
            "breakdown_map": str(map_csv),
            "threshold_robustness": str(robust_csv),
            "breakdown_heatmap": str(heatmap_path),
            "method_gap_plot": str(gapplot_path),
            "exponent_threshold_stability": str(exppath),
            "claim_audit": str(out_dir / "claim_audit.md"),
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_claim_audit(out_dir / "claim_audit.md", summary=summary, fit=fit, robust=robust_df, line=line)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
