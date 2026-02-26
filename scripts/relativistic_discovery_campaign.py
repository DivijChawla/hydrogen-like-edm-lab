#!/usr/bin/env python3
"""Stress-test a relativistic-vs-nonrel renormalization anomaly claim."""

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

from hydrogen_edm.collapse import pair_breakdown_maps_rms_matched
from hydrogen_edm.crossover import breakdown_map_from_scan
from hydrogen_edm.pt_profiles import convert_sigma_between_profiles


def _parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _drop_sigma(df: pd.DataFrame, sigma: float, tol: float = 1e-6) -> pd.DataFrame:
    return df.loc[~np.isclose(df["sigma"].to_numpy(float), float(sigma), atol=tol, rtol=0.0)].copy()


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
    if "sigma_gaussian" in p.columns:
        sigma = np.log10(p["sigma_gaussian"].to_numpy(float))
    else:
        sigma = np.log10(p["sigma"].to_numpy(float))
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
    k = np.asarray(kb, dtype=float)
    return (
        float(beta[1]),
        float(np.quantile(k, 0.05)),
        float(np.quantile(k, 0.95)),
        k,
    )


@dataclass(frozen=True)
class CaseResult:
    case_name: str
    family: str
    threshold_table: pd.DataFrame
    metrics: dict[str, float]
    passes_case_rule: bool


def _threshold_table(
    d_g: pd.DataFrame,
    d_y: pd.DataFrame,
    n_g: pd.DataFrame,
    n_y: pd.DataFrame,
    *,
    thresholds: list[float],
    bootstrap: int,
    seed_base: int,
) -> pd.DataFrame:
    rows = []
    for i, t in enumerate(thresholds):
        try:
            dm_g = breakdown_map_from_scan(d_g, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
            dm_y = breakdown_map_from_scan(d_y, threshold=t).rename(columns={"c_breakdown": "g_breakdown"})
            dpair = pair_breakdown_maps_rms_matched(dm_g, dm_y)
            kz_d, kz_d_lo, kz_d_hi, boot_d = _fit_kz(dpair, bootstrap=bootstrap, seed=seed_base + 1000 + i)
            d_pairs = int(np.isfinite(dpair["ratio"]).sum())
        except Exception:
            kz_d = kz_d_lo = kz_d_hi = float("nan")
            boot_d = np.asarray([float("nan")], dtype=float)
            d_pairs = 0

        try:
            nm_g = _map_nonrel(n_g, t)
            nm_y = _map_nonrel(n_y, t)
            npair = pair_breakdown_maps_rms_matched(nm_g, nm_y)
            kz_n, kz_n_lo, kz_n_hi, boot_n = _fit_kz(npair, bootstrap=bootstrap, seed=seed_base + 2000 + i)
            n_pairs = int(np.isfinite(npair["ratio"]).sum())
        except Exception:
            kz_n = kz_n_lo = kz_n_hi = float("nan")
            boot_n = np.asarray([float("nan")], dtype=float)
            n_pairs = 0

        valid_boot = np.isfinite(boot_d) & np.isfinite(boot_n)
        if valid_boot.any():
            b = min(int(np.sum(np.isfinite(boot_d))), int(np.sum(np.isfinite(boot_n))))
            db = boot_d[np.isfinite(boot_d)][:b]
            nb = boot_n[np.isfinite(boot_n)][:b]
            diff = db - nb
            delta_lo = float(np.quantile(diff, 0.05))
            delta_hi = float(np.quantile(diff, 0.95))
        else:
            delta_lo = float("nan")
            delta_hi = float("nan")

        rows.append(
            {
                "threshold": float(t),
                "kz_dirac": float(kz_d),
                "kz_dirac_lo": float(kz_d_lo),
                "kz_dirac_hi": float(kz_d_hi),
                "kz_nonrel": float(kz_n),
                "kz_nonrel_lo": float(kz_n_lo),
                "kz_nonrel_hi": float(kz_n_hi),
                "delta": float(kz_d - kz_n) if np.isfinite(kz_d) and np.isfinite(kz_n) else float("nan"),
                "delta_lo": float(delta_lo),
                "delta_hi": float(delta_hi),
                "n_pairs_dirac": float(d_pairs),
                "n_pairs_nonrel": float(n_pairs),
            }
        )
    return pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)


def _table_metrics(df: pd.DataFrame) -> dict[str, float]:
    d = df[np.isfinite(df["delta"])].copy()
    if d.empty:
        return {
            "threshold_count": 0.0,
            "kz_dirac_mean": float("nan"),
            "kz_nonrel_mean": float("nan"),
            "delta_mean": float("nan"),
            "kz_dirac_hi_max": float("nan"),
            "kz_dirac_span": float("nan"),
            "kz_nonrel_abs_max": float("nan"),
            "delta_hi_max": float("nan"),
            "delta_lo_min": float("nan"),
        }
    return {
        "threshold_count": float(len(d)),
        "kz_dirac_mean": float(d["kz_dirac"].mean()),
        "kz_nonrel_mean": float(d["kz_nonrel"].mean()),
        "delta_mean": float(d["delta"].mean()),
        "kz_dirac_hi_max": float(d["kz_dirac_hi"].max()),
        "kz_dirac_span": float(d["kz_dirac"].max() - d["kz_dirac"].min()),
        "kz_nonrel_abs_max": float(np.max(np.abs(d["kz_nonrel"]))),
        "delta_hi_max": float(d["delta_hi"].max()),
        "delta_lo_min": float(d["delta_lo"].min()),
    }


def _passes_case_rule(metrics: dict[str, float], *, delta_hi_margin: float) -> bool:
    if int(metrics["threshold_count"]) < 3:
        return False
    checks = [
        np.isfinite(metrics["kz_dirac_hi_max"]) and metrics["kz_dirac_hi_max"] < -0.15,
        np.isfinite(metrics["kz_nonrel_abs_max"]) and metrics["kz_nonrel_abs_max"] < 0.20,
        np.isfinite(metrics["delta_hi_max"]) and metrics["delta_hi_max"] < delta_hi_margin,
        np.isfinite(metrics["kz_dirac_span"]) and metrics["kz_dirac_span"] < 0.15,
    ]
    return bool(all(checks))


def _decimate(df: pd.DataFrame, coupling_col: str, step: int) -> pd.DataFrame:
    if step <= 1:
        return df.copy()
    rows = []
    for _, grp in df.groupby(["Z", "sigma", "n_max"], as_index=False):
        g = grp.sort_values(coupling_col).iloc[::step, :]
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _run_case(
    *,
    case_name: str,
    family: str,
    d_g: pd.DataFrame,
    d_y: pd.DataFrame,
    n_g: pd.DataFrame,
    n_y: pd.DataFrame,
    thresholds: list[float],
    bootstrap: int,
    seed: int,
    delta_hi_margin: float,
) -> CaseResult:
    tt = _threshold_table(
        d_g,
        d_y,
        n_g,
        n_y,
        thresholds=thresholds,
        bootstrap=bootstrap,
        seed_base=seed,
    )
    metrics = _table_metrics(tt)
    ok = _passes_case_rule(metrics, delta_hi_margin=delta_hi_margin)
    return CaseResult(case_name=case_name, family=family, threshold_table=tt, metrics=metrics, passes_case_rule=ok)


def _plot_threshold_baseline(df: pd.DataFrame, out_path: Path) -> None:
    x = df["threshold"].to_numpy(float)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    axes[0].semilogx(x, df["kz_dirac"], "o-", label="Dirac", color="tab:blue")
    axes[0].fill_between(x, df["kz_dirac_lo"], df["kz_dirac_hi"], color="tab:blue", alpha=0.16)
    axes[0].semilogx(x, df["kz_nonrel"], "o-", label="Nonrel", color="tab:orange")
    axes[0].fill_between(x, df["kz_nonrel_lo"], df["kz_nonrel_hi"], color="tab:orange", alpha=0.16)
    axes[0].axhline(0.0, color="k", lw=1, ls="--")
    axes[0].set_xlabel("gap threshold")
    axes[0].set_ylabel(r"$k_Z$")
    axes[0].set_title("Profile-ratio Z exponent")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend(frameon=False)

    axes[1].semilogx(x, df["delta"], "o-", color="tab:red")
    axes[1].fill_between(x, df["delta_lo"], df["delta_hi"], color="tab:red", alpha=0.16)
    axes[1].axhline(0.0, color="k", lw=1, ls="--")
    axes[1].set_xlabel("gap threshold")
    axes[1].set_ylabel(r"$\Delta k_Z$")
    axes[1].set_title("Dirac - Nonrel")
    axes[1].grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_stress_delta(stress_df: pd.DataFrame, out_path: Path) -> None:
    families = list(dict.fromkeys(stress_df["family"].tolist()))
    x = np.arange(len(stress_df))
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    cmap = plt.get_cmap("tab10")
    for i, fam in enumerate(families):
        sub = stress_df[stress_df["family"] == fam]
        idx = sub.index.to_numpy()
        ax.scatter(idx, sub["delta_hi_max"], s=26, alpha=0.85, color=cmap(i % 10), label=fam)
    ax.axhline(0.0, color="k", lw=1, ls="--")
    ax.axhline(-0.05, color="tab:gray", lw=1, ls=":")
    ax.set_xticks(x, stress_df["case_name"], rotation=90)
    ax.set_ylabel("delta_hi_max")
    ax.set_title("Stress-case upper CI bound for Delta kZ")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(frameon=False, ncols=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_pass_rates(pass_rates: pd.DataFrame, out_path: Path) -> None:
    if pass_rates.empty:
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        ax.text(0.5, 0.5, "No stress families available", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out_path, dpi=220)
        plt.close(fig)
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(pass_rates["family"], pass_rates["pass_rate"], color="tab:green", alpha=0.75)
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("case pass fraction")
    ax.set_title("Stress-family pass rates")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--dirac-gaussian-full-scan", required=True)
    p.add_argument("--dirac-yukawa-rms-full-scan", required=True)
    p.add_argument("--nonrel-gaussian-full-scan", required=True)
    p.add_argument("--nonrel-yukawa-rms-full-scan", required=True)
    p.add_argument("--output-dir", default="outputs/relativistic_discovery_campaign")
    p.add_argument("--thresholds", default="1e-6,3e-6,1e-5,3e-5,1e-4")
    p.add_argument("--decimation-steps", default="1,2,3,4")
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--delta-hi-margin", type=float, default=-0.05)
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

    thresholds = _parse_float_list(args.thresholds)
    decimation_steps = _parse_int_list(args.decimation_steps)

    cases: list[CaseResult] = []

    # Baseline
    base = _run_case(
        case_name="baseline",
        family="baseline",
        d_g=d_g,
        d_y=d_y,
        n_g=n_g,
        n_y=n_y,
        thresholds=thresholds,
        bootstrap=args.bootstrap,
        seed=args.seed,
        delta_hi_margin=args.delta_hi_margin,
    )
    cases.append(base)

    # Coupling-grid decimation stress
    for step in decimation_steps:
        cdg = _decimate(d_g, "c_s", step)
        cdy = _decimate(d_y, "c_s", step)
        cng = _decimate(n_g, "g_pt", step)
        cny = _decimate(n_y, "g_pt", step)
        cases.append(
            _run_case(
                case_name=f"decimate_{step}",
                family="decimation",
                d_g=cdg,
                d_y=cdy,
                n_g=cng,
                n_y=cny,
                thresholds=thresholds,
                bootstrap=max(250, args.bootstrap // 2),
                seed=args.seed + 100 * step,
                delta_hi_margin=args.delta_hi_margin,
            )
        )

    # Leave-one-Z-out stress
    z_common = sorted(set(d_g["Z"].astype(int).unique().tolist()) & set(n_g["Z"].astype(int).unique().tolist()))
    for z in z_common:
        cases.append(
            _run_case(
                case_name=f"loo_Z_{z}",
                family="loo_Z",
                d_g=d_g[d_g["Z"] != z],
                d_y=d_y[d_y["Z"] != z],
                n_g=n_g[n_g["Z"] != z],
                n_y=n_y[n_y["Z"] != z],
                thresholds=thresholds,
                bootstrap=max(250, args.bootstrap // 2),
                seed=args.seed + 3000 + int(z),
                delta_hi_margin=args.delta_hi_margin,
            )
        )

    # Leave-one-nmax-out stress
    nmax_common = sorted(
        set(d_g["n_max"].astype(int).unique().tolist())
        & set(d_y["n_max"].astype(int).unique().tolist())
        & set(n_g["n_max"].astype(int).unique().tolist())
        & set(n_y["n_max"].astype(int).unique().tolist())
    )
    for nmax in nmax_common:
        cases.append(
            _run_case(
                case_name=f"loo_nmax_{nmax}",
                family="loo_nmax",
                d_g=d_g[d_g["n_max"] != nmax],
                d_y=d_y[d_y["n_max"] != nmax],
                n_g=n_g[n_g["n_max"] != nmax],
                n_y=n_y[n_y["n_max"] != nmax],
                thresholds=thresholds,
                bootstrap=max(250, args.bootstrap // 2),
                seed=args.seed + 5000 + int(nmax),
                delta_hi_margin=args.delta_hi_margin,
            )
        )

    # Leave-one-sigma-out stress on common Gaussian sigmas (with RMS-matched Yukawa removal).
    d_sig = {round(float(x), 6) for x in d_g["sigma"].unique().tolist()}
    n_sig = {round(float(x), 6) for x in n_g["sigma"].unique().tolist()}
    sigma_common = sorted(d_sig & n_sig)
    for s in sigma_common:
        sy = float(convert_sigma_between_profiles(float(s), "gaussian", "yukawa"))
        cases.append(
            _run_case(
                case_name=f"loo_sigma_{s:.6f}",
                family="loo_sigma",
                d_g=_drop_sigma(d_g, float(s)),
                d_y=_drop_sigma(d_y, sy),
                n_g=_drop_sigma(n_g, float(s)),
                n_y=_drop_sigma(n_y, sy),
                thresholds=thresholds,
                bootstrap=max(250, args.bootstrap // 2),
                seed=args.seed + 7000 + int(round(1e6 * s)),
                delta_hi_margin=args.delta_hi_margin,
            )
        )

    # Save per-case tables
    case_rows = []
    for case in cases:
        tt_path = out_dir / f"threshold_table_{case.case_name}.csv"
        case.threshold_table.to_csv(tt_path, index=False)
        case_rows.append(
            {
                "case_name": case.case_name,
                "family": case.family,
                **case.metrics,
                "passes_case_rule": float(case.passes_case_rule),
                "threshold_table": str(tt_path),
            }
        )
    cases_df = pd.DataFrame(case_rows)
    cases_csv = out_dir / "stress_case_metrics.csv"
    cases_df.to_csv(cases_csv, index=False)

    family_df = (
        cases_df.groupby("family", as_index=False)
        .agg(
            pass_rate=("passes_case_rule", "mean"),
            n_cases=("case_name", "count"),
            worst_delta_hi_max=("delta_hi_max", "max"),
            median_delta_mean=("delta_mean", "median"),
        )
        .sort_values("family")
    )
    family_csv = out_dir / "stress_family_summary.csv"
    family_df.to_csv(family_csv, index=False)

    _plot_threshold_baseline(base.threshold_table, fig_dir / "baseline_threshold_scan.png")
    stress_plot_df = cases_df[cases_df["family"] != "baseline"].reset_index(drop=True)
    _plot_stress_delta(stress_plot_df, fig_dir / "stress_delta_hi_max.png")
    _plot_pass_rates(family_df[family_df["family"] != "baseline"], fig_dir / "stress_pass_rates.png")

    def _family_stat(family: str) -> tuple[float, int]:
        sub = family_df[family_df["family"] == family]
        if sub.empty:
            return float("nan"), 0
        return float(sub["pass_rate"].iloc[0]), int(sub["n_cases"].iloc[0])

    dec_rate, dec_n = _family_stat("decimation")
    looz_rate, looz_n = _family_stat("loo_Z")
    loon_rate, loon_n = _family_stat("loo_nmax")
    loos_rate, loos_n = _family_stat("loo_sigma")
    stress_worst = float(stress_plot_df["delta_hi_max"].max()) if not stress_plot_df.empty else float("nan")

    gates = {
        "baseline_case_rule": {
            "value": bool(base.passes_case_rule),
            "criterion": "baseline must pass case rule",
            "pass": bool(base.passes_case_rule),
        },
        "decimation_pass_rate": {
            "value": dec_rate,
            "criterion": ">= 0.75",
            "pass": bool((dec_n == 0) or (np.isfinite(dec_rate) and dec_rate >= 0.75)),
        },
        "loo_Z_pass_rate": {
            "value": looz_rate,
            "criterion": ">= 0.90",
            "pass": bool((looz_n == 0) or (np.isfinite(looz_rate) and looz_rate >= 0.90)),
        },
        "loo_nmax_pass_rate": {
            "value": loon_rate,
            "criterion": ">= 0.50 (N/A if no common n_max)",
            "pass": bool((loon_n == 0) or (np.isfinite(loon_rate) and loon_rate >= 0.50)),
        },
        "loo_sigma_pass_rate": {
            "value": loos_rate,
            "criterion": ">= 0.75",
            "pass": bool((loos_n == 0) or (np.isfinite(loos_rate) and loos_rate >= 0.75)),
        },
        "stress_worst_delta_hi_max": {
            "value": stress_worst,
            "criterion": "< -0.02",
            "pass": bool(np.isfinite(stress_worst) and stress_worst < -0.02),
        },
    }
    all_pass = all(g["pass"] for g in gates.values())

    summary = {
        "thresholds": thresholds,
        "decimation_steps": decimation_steps,
        "delta_hi_margin": float(args.delta_hi_margin),
        "baseline_metrics": base.metrics,
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "case_metrics": str(cases_csv),
            "family_summary": str(family_csv),
            "baseline_table": str(out_dir / "threshold_table_baseline.csv"),
            "baseline_fig": str(fig_dir / "baseline_threshold_scan.png"),
            "stress_delta_fig": str(fig_dir / "stress_delta_hi_max.png"),
            "stress_pass_rate_fig": str(fig_dir / "stress_pass_rates.png"),
        },
        "note": "passes indicate robust relativistic-only renormalization anomaly within this toy model; not a fundamental-physics discovery by itself",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Relativistic Discovery Campaign Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Baseline metrics",
        f"- mean kZ (Dirac): {base.metrics['kz_dirac_mean']:.3f}",
        f"- mean kZ (Nonrel): {base.metrics['kz_nonrel_mean']:.3f}",
        f"- mean delta: {base.metrics['delta_mean']:.3f}",
        f"- delta_hi_max: {base.metrics['delta_hi_max']:.3f}",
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
            "## Scope note",
            "- This is a stress-tested computational anomaly claim in a controlled toy framework.",
            "- A true fundamental-physics discovery requires real-operator, many-body, and literature non-overlap closure.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
