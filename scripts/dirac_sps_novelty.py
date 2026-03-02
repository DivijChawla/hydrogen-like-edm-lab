#!/usr/bin/env python3
"""Novelty-gate scan for the one-electron Dirac-SPS workflow."""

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

from hydrogen_edm.basis_dirac import DiracState, build_dirac_basis
from hydrogen_edm.dirac_sps import (
    build_dirac_h0,
    build_dirac_hamiltonian,
    build_dirac_sps_matrix,
    build_dirac_z_matrix,
)
from hydrogen_edm.solver import adiabatic_index, diagonalize, induced_dipole_from_mixing


@dataclass(frozen=True)
class GridConfig:
    z_values: tuple[int, ...]
    nmax_values: tuple[int, ...]
    sigma_values: tuple[float, ...]
    c_values: tuple[float, ...]
    nuclear_profile: str = "gaussian"


def parse_int_list(text: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in text.split(",") if x.strip())


def parse_float_list(text: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def _ground_ref_index(basis) -> int:
    try:
        return basis.index[DiracState(n=1, kappa=-1, m_j=0.5)]
    except KeyError:
        h0 = build_dirac_h0(basis)
        return int(np.argmin(np.diag(h0)))


def run_scan(cfg: GridConfig) -> pd.DataFrame:
    rows = []
    for z in cfg.z_values:
        for nmax in cfg.nmax_values:
            basis = build_dirac_basis(n_max=nmax, z_nuc=z, m_j_filter=[-0.5, 0.5])
            h0 = build_dirac_h0(basis)
            e = np.diag(h0)
            z_op = build_dirac_z_matrix(basis)
            gidx = _ground_ref_index(basis)
            dim = len(basis)

            for sigma in cfg.sigma_values:
                hsps_unit = build_dirac_sps_matrix(
                    basis, c_s=1.0, sigma=sigma, nuclear_profile=cfg.nuclear_profile
                )
                d_unit = induced_dipole_from_mixing(e, z_op, hsps_unit, gidx)

                for c_s in cfg.c_values:
                    d_pert = c_s * d_unit
                    h = build_dirac_hamiltonian(
                        basis,
                        c_s=c_s,
                        sigma=sigma,
                        nuclear_profile=cfg.nuclear_profile,
                    )
                    _, evecs = diagonalize(h)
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
                            "c_s": c_s,
                            "nuclear_profile": cfg.nuclear_profile,
                            "basis_dim": dim,
                            "d_perturbative": d_pert,
                            "d_diagonalized": d_diag,
                            "abs_method_gap": abs_gap,
                            "rel_method_gap": rel_gap,
                            "d_over_c": d_diag / c_s,
                        }
                    )
    return pd.DataFrame(rows)


def _largest_c_below_threshold(sub: pd.DataFrame, threshold: float) -> float:
    ok = sub.loc[sub["rel_method_gap"] <= threshold, "c_s"]
    return float(ok.max()) if not ok.empty else float("nan")


def extract_breakdown_map(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for (z, sigma, nmax), grp in df.groupby(["Z", "sigma", "n_max"], as_index=False):
        rows.append(
            {
                "Z": int(z),
                "sigma": float(sigma),
                "n_max": int(nmax),
                "c_breakdown": _largest_c_below_threshold(grp, threshold),
                "threshold": float(threshold),
            }
        )
    return pd.DataFrame(rows).sort_values(["n_max", "sigma", "Z"]).reset_index(drop=True)


def fit_power_law(map_df: pd.DataFrame, n_boot: int = 500, seed: int = 7) -> dict[str, float]:
    valid = map_df[np.isfinite(map_df["c_breakdown"]) & (map_df["c_breakdown"] > 0)].copy()
    if len(valid) < 6:
        return {k: float("nan") for k in ["intercept", "exp_Z", "exp_sigma", "exp_nmax"]}

    use_nmax = valid["n_max"].nunique() > 1
    cols = [
        np.ones(len(valid)),
        np.log(valid["Z"].to_numpy(float)),
        np.log(valid["sigma"].to_numpy(float)),
    ]
    if use_nmax:
        cols.append(np.log(valid["n_max"].to_numpy(float)))
    X = np.column_stack(cols)
    y = np.log(valid["c_breakdown"].to_numpy(float))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(valid), size=len(valid))
        bb, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        boots.append(bb)
    b = np.array(boots)

    def q(col: int, qv: float) -> float:
        return float(np.quantile(b[:, col], qv))

    out = {
        "n_points": int(len(valid)),
        "intercept": float(beta[0]),
        "exp_Z": float(beta[1]),
        "exp_sigma": float(beta[2]),
        "exp_Z_lo": q(1, 0.05),
        "exp_Z_hi": q(1, 0.95),
        "exp_sigma_lo": q(2, 0.05),
        "exp_sigma_hi": q(2, 0.95),
    }
    if use_nmax:
        out.update({"exp_nmax": float(beta[3]), "exp_nmax_lo": q(3, 0.05), "exp_nmax_hi": q(3, 0.95)})
    else:
        out.update({"exp_nmax": float("nan"), "exp_nmax_lo": float("nan"), "exp_nmax_hi": float("nan")})
    return out


def threshold_robustness(df: pd.DataFrame, thresholds: list[float], n_boot: int) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        m = extract_breakdown_map(df, t)
        fit = fit_power_law(m, n_boot=n_boot)
        rows.append({"threshold": t, **fit, "finite_points": int(np.isfinite(m["c_breakdown"]).sum())})
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def _make_figures(df: pd.DataFrame, map_df: pd.DataFrame, robust: pd.DataFrame, out_dir: Path, nmax_ref: int, sigma_ref: float, threshold: float) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # heatmap
    sub = map_df[map_df["n_max"] == nmax_ref]
    if sub.empty:
        sub = map_df
    z_vals = sorted(sub["Z"].unique())
    s_vals = sorted(sub["sigma"].unique())
    grid = np.full((len(s_vals), len(z_vals)), np.nan)
    for i, s in enumerate(s_vals):
        for j, z in enumerate(z_vals):
            m = sub[(sub["sigma"] == s) & (sub["Z"] == z)]
            if not m.empty:
                c = float(m.iloc[0]["c_breakdown"])
                if np.isfinite(c) and c > 0:
                    grid[i, j] = np.log10(c)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="magma")
    ax.set_xticks(np.arange(len(z_vals)), labels=[str(z) for z in z_vals])
    ax.set_yticks(np.arange(len(s_vals)), labels=[f"{s:.2f}" for s in s_vals])
    ax.set_xlabel("Z")
    ax.set_ylabel(r"$\sigma$")
    ax.set_title(rf"$\log_{{10}}(c_{{break}})$ at $n_{{max}}={nmax_ref}$")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"$\log_{10}(c_{break})$")
    fig.tight_layout()
    p_heat = out_dir / "dirac_breakdown_heatmap.png"
    fig.savefig(p_heat, dpi=220)
    plt.close(fig)

    # method-gap
    sub2 = df[(df["n_max"] == nmax_ref) & (np.isclose(df["sigma"], sigma_ref))]
    if sub2.empty:
        n_pick = int(np.sort(df["n_max"].unique())[0])
        s_pick = float(np.sort(df["sigma"].unique())[0])
        sub2 = df[(df["n_max"] == n_pick) & (np.isclose(df["sigma"], s_pick))]
        nmax_ref, sigma_ref = n_pick, s_pick
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for z in sorted(sub2["Z"].unique()):
        s = sub2[sub2["Z"] == z].sort_values("c_s")
        ax.loglog(s["c_s"], s["rel_method_gap"], "o-", ms=3, lw=1.2, label=f"Z={z}")
    ax.axhline(threshold, color="k", ls="--", lw=1)
    ax.set_xlabel(r"$C_S$")
    ax.set_ylabel("relative method gap")
    ax.set_title(rf"Dirac-SPS gap curves at $n_{{max}}={nmax_ref}$, $\sigma={sigma_ref}$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncols=2, fontsize=8)
    fig.tight_layout()
    p_gap = out_dir / "dirac_method_gap_vs_cs.png"
    fig.savefig(p_gap, dpi=220)
    plt.close(fig)

    # exponent stability
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = robust["threshold"].to_numpy(float)
    for key, lo, hi, color in [
        ("exp_Z", "exp_Z_lo", "exp_Z_hi", "tab:blue"),
        ("exp_sigma", "exp_sigma_lo", "exp_sigma_hi", "tab:orange"),
    ]:
        y = robust[key].to_numpy(float)
        ylo = robust[lo].to_numpy(float)
        yhi = robust[hi].to_numpy(float)
        ax.semilogx(x, y, "o-", color=color, label=key)
        ax.fill_between(x, ylo, yhi, alpha=0.15, color=color)
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set_xlabel("gap threshold")
    ax.set_ylabel("exponent")
    ax.set_title("Dirac-SPS exponent stability vs threshold")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    p_exp = out_dir / "dirac_exponent_threshold_stability.png"
    fig.savefig(p_exp, dpi=220)
    plt.close(fig)

    return {"heatmap": str(p_heat), "gap": str(p_gap), "exponent_stability": str(p_exp)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="outputs/dirac_sps_novelty")
    p.add_argument("--z-values", default="20,30,40,50")
    p.add_argument("--nmax-values", default="4,5,6")
    p.add_argument("--sigma-values", default="0.10,0.20,0.35")
    p.add_argument("--c-min-log10", type=float, default=-8.0)
    p.add_argument("--c-max-log10", type=float, default=-1.0)
    p.add_argument("--c-num", type=int, default=41)
    p.add_argument("--nuclear-profile", default="gaussian", choices=["gaussian", "yukawa"])
    p.add_argument("--gap-threshold", type=float, default=1e-5)
    p.add_argument("--threshold-grid", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--nmax-ref", type=int, default=6)
    p.add_argument("--sigma-ref", type=float, default=0.20)
    args = p.parse_args()

    cfg = GridConfig(
        z_values=parse_int_list(args.z_values),
        nmax_values=parse_int_list(args.nmax_values),
        sigma_values=parse_float_list(args.sigma_values),
        c_values=tuple(float(x) for x in np.logspace(args.c_min_log10, args.c_max_log10, args.c_num)),
        nuclear_profile=args.nuclear_profile,
    )

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = run_scan(cfg)
    map_df = extract_breakdown_map(df, args.gap_threshold)
    robust = threshold_robustness(df, [float(x) for x in args.threshold_grid.split(",")], max(200, args.bootstrap // 2))
    fit = fit_power_law(map_df, n_boot=args.bootstrap)

    figs = _make_figures(
        df,
        map_df,
        robust,
        fig_dir,
        nmax_ref=args.nmax_ref,
        sigma_ref=args.sigma_ref,
        threshold=args.gap_threshold,
    )

    scan_csv = out_dir / "full_scan.csv"
    map_csv = out_dir / "breakdown_map.csv"
    robust_csv = out_dir / "threshold_robustness.csv"
    df.to_csv(scan_csv, index=False)
    map_df.to_csv(map_csv, index=False)
    robust.to_csv(robust_csv, index=False)

    summary = {
        "scan_rows": int(len(df)),
        "breakdown_rows": int(len(map_df)),
        "nuclear_profile": args.nuclear_profile,
        "gap_threshold": float(args.gap_threshold),
        "fit": fit,
        "grid": {
            "Z": list(cfg.z_values),
            "n_max": list(cfg.nmax_values),
            "sigma": list(cfg.sigma_values),
            "c_min_log10": args.c_min_log10,
            "c_max_log10": args.c_max_log10,
            "c_num": args.c_num,
        },
        "files": {
            "full_scan": str(scan_csv),
            "breakdown_map": str(map_csv),
            "threshold_robustness": str(robust_csv),
            **figs,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Simple claim note
    z_lo = fit.get("exp_Z_lo", float("nan"))
    z_hi = fit.get("exp_Z_hi", float("nan"))
    status = (
        "sign-stable negative Z scaling"
        if np.isfinite(z_hi) and z_hi < 0
        else "sign-stable positive Z scaling"
        if np.isfinite(z_lo) and z_lo > 0
        else "Z scaling sign unresolved"
    )
    (out_dir / "claim_audit.md").write_text(
        "\n".join(
            [
                "# Dirac-SPS One-Electron Claim Audit",
                "",
                f"- profile: `{args.nuclear_profile}`",
                f"- scan rows: {len(df)}",
                f"- breakdown points: {len(map_df)}",
                f"- exp_Z = {fit.get('exp_Z', float('nan')):.3f} "
                f"[{fit.get('exp_Z_lo', float('nan')):.3f}, {fit.get('exp_Z_hi', float('nan')):.3f}]",
                f"- exp_sigma = {fit.get('exp_sigma', float('nan')):.3f} "
                f"[{fit.get('exp_sigma_lo', float('nan')):.3f}, {fit.get('exp_sigma_hi', float('nan')):.3f}]",
                f"- status: {status}",
                "",
                "Note: this is a one-electron Dirac-Coulomb model, not a full many-body EDM calculation.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
