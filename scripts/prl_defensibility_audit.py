#!/usr/bin/env python3
"""Referee-grade defensibility audit for direct eEDM bound extraction."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.fit_global import compare_to_literature_bounds, fit_joint_cs_de, parameter_bound_from_fit


def _subset_cov(cov: pd.DataFrame, kept_ids: set[str]) -> pd.DataFrame:
    if cov.empty:
        return cov
    mask = cov["obs_id_i"].astype(str).isin(kept_ids) & cov["obs_id_j"].astype(str).isin(kept_ids)
    return cov.loc[mask].copy()


def _fit_summary_dict(fit_mode: str, fit_obj, rows_used: int, rows_lit: int) -> dict:
    return {
        "fit": {
            "c_s_hat": float(fit_obj.c_s_hat),
            "d_e_hat": float(fit_obj.d_e_hat),
            "c_s_sigma": float(fit_obj.c_s_sigma),
            "d_e_sigma": float(fit_obj.d_e_sigma),
            "cov_csd": float(fit_obj.cov_csd),
            "chi2": float(fit_obj.chi2),
            "ndof": int(fit_obj.ndof),
            "ci_level": float(fit_obj.ci_level),
            "fit_mode": str(fit_mode),
        },
        "rows_used": int(rows_used),
        "rows_with_literature_coeff": int(rows_lit),
        "rows_with_model_coeff": 0,
    }


def _build_covariance(used: pd.DataFrame, covariance_df: pd.DataFrame | None) -> np.ndarray:
    stat = used["stat_err"].to_numpy(float)
    syst = used["syst_err"].to_numpy(float)
    c = np.diag(stat * stat + syst * syst)

    groups: dict[str, list[int]] = {}
    for i, g in enumerate(used["corr_group"].astype(str).tolist()):
        groups.setdefault(str(g), []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        s = syst[idx]
        block = np.outer(s, s)
        for ii, i in enumerate(idx):
            for jj, j in enumerate(idx):
                if i == j:
                    continue
                c[i, j] += block[ii, jj]

    if covariance_df is None or covariance_df.empty:
        return 0.5 * (c + c.T)
    if "obs_id" not in used.columns:
        return 0.5 * (c + c.T)

    id_to_idx = {str(v): i for i, v in enumerate(used["obs_id"].astype(str).tolist())}
    sigma_total = np.sqrt(stat * stat + syst * syst)

    for _, row in covariance_df.iterrows():
        oi = str(row["obs_id_i"])
        oj = str(row["obs_id_j"])
        if oi not in id_to_idx or oj not in id_to_idx:
            continue
        i = id_to_idx[oi]
        j = id_to_idx[oj]
        if "covariance" in row and pd.notna(row["covariance"]):
            cov_ij = float(row["covariance"])
        elif "rho" in row and pd.notna(row["rho"]):
            cov_ij = float(row["rho"]) * float(sigma_total[i]) * float(sigma_total[j])
        else:
            continue

        if i == j:
            c[i, i] += cov_ij
        else:
            c[i, j] += cov_ij
            c[j, i] += cov_ij

    return 0.5 * (c + c.T)


def _information_shares(used: pd.DataFrame, covariance_df: pd.DataFrame) -> pd.DataFrame:
    c = _build_covariance(used, covariance_df)
    scale = max(float(np.max(np.abs(c))), 1e-300)
    c_scaled = c / scale

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p_scaled = np.linalg.pinv(c_scaled, rcond=1e-30)
    p = p_scaled / scale
    k = used["k_de"].to_numpy(float)
    v = p @ k
    contrib = k * v

    pos = np.clip(contrib, 0.0, None)
    if float(np.sum(pos)) <= 0.0:
        w = np.abs(contrib)
    else:
        w = pos
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        share = np.zeros_like(w)
    else:
        share = w / w_sum

    out = used.copy()
    out["info_contribution"] = contrib
    out["info_share"] = share
    out["info_share_pct"] = 100.0 * share
    out["abs_info_contribution"] = np.abs(contrib)
    return out.sort_values("info_share", ascending=False).reset_index(drop=True)


def _plot_drop_inflation(drop_df: pd.DataFrame, out_path: Path) -> None:
    rank = drop_df.sort_values("inflation_factor", ascending=False).reset_index(drop=True)
    labels = rank["system"].astype(str).tolist()
    x = np.arange(len(rank))
    y = rank["inflation_factor"].to_numpy(float)
    colors = ["#b2182b" if p < 1.0 else "#2166ac" for p in rank["improvement_factor"].to_numpy(float)]

    fig, ax = plt.subplots(figsize=(max(8.0, 0.72 * len(rank)), 3.8))
    ax.bar(x, y, color=colors)
    ax.axhline(1.0, color="black", lw=1.1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Bound inflation factor (drop/full)")
    ax.set_title("Single-drop influence on de-only bound")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_audit(
    *,
    experiment_csv: Path,
    covariance_csv: Path,
    prior_bounds_csv: Path,
    loo_detail_csv: Path,
    correlation_summary_json: Path,
    output_dir: Path,
    ci_level: float,
    max_single_drop_inflation: float,
    min_single_drop_pass_rate: float,
    max_top_share: float,
    min_n_eff: float,
    min_delete2_pass_rate: float,
    frontier_max_single_drop_inflation: float,
    frontier_max_top_share: float,
    frontier_min_n_eff: float,
) -> dict:
    exp = pd.read_csv(experiment_csv)
    cov = pd.read_csv(covariance_csv)
    pri = pd.read_csv(prior_bounds_csv)
    loo = pd.read_csv(loo_detail_csv)
    cor = json.loads(correlation_summary_json.read_text(encoding="utf-8"))

    full_fit, used = fit_joint_cs_de(
        exp,
        pd.DataFrame(),
        ci_level=ci_level,
        blind_tag=None,
        covariance_df=cov,
        fit_mode="de-only",
    )
    full_bound = float(parameter_bound_from_fit(full_fit, parameter="d_e"))

    full_summary = _fit_summary_dict("de-only", full_fit, len(used), int((used["coeff_source"] == "literature_row").sum()))
    full_cmp = compare_to_literature_bounds(
        fit_summary=full_summary,
        prior_bounds=pri,
        parameter="d_e",
        fit_mode="de-only",
        normalize_to_fit_ci=True,
    )

    # Single-drop metrics from existing LOO output.
    d = loo[loo["fit_mode"].astype(str) == "de-only"].copy()
    d = d[d["drop_obs_id"].astype(str) != "__none__"].copy()
    obs_to_system = {str(r["obs_id"]): str(r["system"]) for _, r in used.iterrows()}
    d["obs_id"] = d["drop_obs_id"].astype(str)
    d["system"] = d["obs_id"].map(lambda x: obs_to_system.get(x, x))
    d["inflation_factor"] = d["bound"].to_numpy(float) / max(full_bound, 1e-300)
    d["delta_bound_pct"] = 100.0 * (d["inflation_factor"] - 1.0)
    has_excl = "passes_vs_prior_excl_self_source" in d.columns
    if has_excl:
        d["passes_vs_prior_excl_self_source"] = d["passes_vs_prior_excl_self_source"].apply(
            lambda x: None if pd.isna(x) else bool(x)
        )

    single_pass_rate = float((d["passes_vs_prior"] == True).mean()) if not d.empty else 0.0
    worst_single_infl = float(d["inflation_factor"].max()) if not d.empty else float("inf")
    if has_excl and not d.empty:
        single_pass_rate_excl = float(
            (d["passes_vs_prior_excl_self_source"].apply(lambda x: True if x is None else bool(x)) == True).mean()
        )
        single_all_excl = bool(
            d["passes_vs_prior_excl_self_source"].apply(lambda x: True if x is None else bool(x)).all()
        )
    else:
        single_pass_rate_excl = single_pass_rate
        single_all_excl = bool(single_pass_rate == 1.0)

    # Delete-2 robustness sweep.
    ids = used["obs_id"].astype(str).tolist()
    del2_rows: list[dict[str, object]] = []
    for a, b in itertools.combinations(ids, 2):
        sub = exp[~exp["obs_id"].astype(str).isin([a, b])].copy()
        kept = set(sub["obs_id"].astype(str).tolist())
        sub_cov = _subset_cov(cov, kept)

        fit_i, used_i = fit_joint_cs_de(
            sub,
            pd.DataFrame(),
            ci_level=ci_level,
            blind_tag=None,
            covariance_df=sub_cov,
            fit_mode="de-only",
        )
        b_i = float(parameter_bound_from_fit(fit_i, parameter="d_e"))
        s_i = _fit_summary_dict("de-only", fit_i, len(used_i), int((used_i["coeff_source"] == "literature_row").sum()))
        c_i = compare_to_literature_bounds(
            fit_summary=s_i,
            prior_bounds=pri,
            parameter="d_e",
            fit_mode="de-only",
            normalize_to_fit_ci=True,
        )
        del2_rows.append(
            {
                "drop_obs_id_1": a,
                "drop_obs_id_2": b,
                "drop_system_1": obs_to_system.get(a, a),
                "drop_system_2": obs_to_system.get(b, b),
                "bound": b_i,
                "inflation_factor": b_i / max(full_bound, 1e-300),
                "improvement_factor": float(c_i["improvement_factor"]),
                "passes_vs_prior": bool(c_i["is_stronger_than_prior_best"]),
            }
        )
    del2 = pd.DataFrame(del2_rows).sort_values("inflation_factor", ascending=False).reset_index(drop=True)
    del2_pass_rate = float((del2["passes_vs_prior"] == True).mean()) if not del2.empty else 0.0
    worst_del2_infl = float(del2["inflation_factor"].max()) if not del2.empty else float("inf")

    # Information concentration (effective number of contributing experiments).
    info_df = _information_shares(used, cov)
    top_share = float(info_df["info_share"].max()) if not info_df.empty else 1.0
    n_eff = float(1.0 / np.sum(np.square(info_df["info_share"].to_numpy(float)))) if not info_df.empty else 0.0

    # Correlation-conditioned check from dedicated audit.
    low_reg = cor.get("low_correlation_regime", {})
    low_corr_all_pass = bool(low_reg.get("all_pass_vs_prior", False))
    low_corr_best = float(low_reg.get("best_improvement_factor", float("nan")))
    low_corr_worst = float(low_reg.get("worst_improvement_factor", float("nan")))

    checks = {
        "single_drop_pass_rate_pass": bool(single_pass_rate >= float(min_single_drop_pass_rate)),
        "single_drop_inflation_pass": bool(worst_single_infl <= float(max_single_drop_inflation)),
        "top_share_pass": bool(top_share <= float(max_top_share)),
        "n_eff_pass": bool(n_eff >= float(min_n_eff)),
        "delete2_pass_rate_pass": bool(del2_pass_rate >= float(min_delete2_pass_rate)),
        "low_corr_regime_pass": bool(low_corr_all_pass),
    }
    defensible = bool(all(checks.values()))

    frontier_checks = {
        "single_drop_all_pass_excl_self_source": bool(single_all_excl),
        "single_drop_inflation_pass": bool(worst_single_infl <= float(frontier_max_single_drop_inflation)),
        "top_share_pass": bool(top_share <= float(frontier_max_top_share)),
        "n_eff_pass": bool(n_eff >= float(frontier_min_n_eff)),
        "low_corr_regime_pass": bool(low_corr_all_pass),
    }
    frontier_defensible = bool(all(frontier_checks.values()))

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    drop_csv = output_dir / "single_drop_table.csv"
    del2_csv = output_dir / "delete2_table.csv"
    info_csv = output_dir / "information_shares.csv"
    drop_fig = fig_dir / "single_drop_inflation.png"

    d.sort_values("inflation_factor", ascending=False).to_csv(drop_csv, index=False)
    del2.to_csv(del2_csv, index=False)
    info_df.to_csv(info_csv, index=False)
    _plot_drop_inflation(d, drop_fig)

    payload = {
        "fit_mode": "de-only",
        "full_bound": full_bound,
        "full_improvement_factor": float(full_cmp["improvement_factor"]),
        "single_drop": {
            "num_cases": int(len(d)),
            "pass_rate": single_pass_rate,
            "pass_rate_excl_self_source": single_pass_rate_excl,
            "all_pass_excl_self_source": bool(single_all_excl),
            "worst_inflation_factor": worst_single_infl,
            "top_rows": d.sort_values("inflation_factor", ascending=False).head(5).to_dict(orient="records"),
        },
        "delete2": {
            "num_cases": int(len(del2)),
            "pass_rate": del2_pass_rate,
            "worst_inflation_factor": worst_del2_infl,
            "top_rows": del2.head(5).to_dict(orient="records"),
        },
        "information_concentration": {
            "top_share": top_share,
            "n_eff": n_eff,
            "top_rows": info_df.head(5)[["obs_id", "system", "info_share", "info_share_pct"]].to_dict(orient="records"),
        },
        "correlation_low_regime": {
            "all_pass_vs_prior": low_corr_all_pass,
            "best_improvement_factor": low_corr_best,
            "worst_improvement_factor": low_corr_worst,
        },
        "thresholds": {
            "max_single_drop_inflation": float(max_single_drop_inflation),
            "min_single_drop_pass_rate": float(min_single_drop_pass_rate),
            "max_top_share": float(max_top_share),
            "min_n_eff": float(min_n_eff),
            "min_delete2_pass_rate": float(min_delete2_pass_rate),
        },
        "checks": checks,
        "defensible_for_public_sota": defensible,
        "frontier_norm_thresholds": {
            "max_single_drop_inflation": float(frontier_max_single_drop_inflation),
            "max_top_share": float(frontier_max_top_share),
            "min_n_eff": float(frontier_min_n_eff),
            "requires_single_drop_all_pass_excl_self_source": True,
            "requires_low_corr_regime_pass": True,
        },
        "frontier_norm_checks": frontier_checks,
        "frontier_norm_defensible": frontier_defensible,
        "artifacts": {
            "single_drop_table": str(drop_csv),
            "delete2_table": str(del2_csv),
            "information_table": str(info_csv),
            "single_drop_figure": str(drop_fig),
        },
    }
    out_json = output_dir / "defensibility_summary.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {drop_csv}")
    print(f"Wrote {del2_csv}")
    print(f"Wrote {info_csv}")
    print(f"Wrote {drop_fig}")
    print(f"Wrote {out_json}")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--covariance-csv", default="data/literature/gaul_berger_2024_covariance.csv")
    p.add_argument("--prior-bounds-csv", default="data/literature/prior_bounds.csv")
    p.add_argument("--loo-detail-csv", default="outputs/prl_claim/robustness/loo_detail.csv")
    p.add_argument("--correlation-summary-json", default="outputs/prl_claim/correlation_audit/correlation_summary.json")
    p.add_argument("--output-dir", default="outputs/prl_claim/defensibility")
    p.add_argument("--ci-level", type=float, default=0.95)

    p.add_argument("--max-single-drop-inflation", type=float, default=1.25)
    p.add_argument("--min-single-drop-pass-rate", type=float, default=0.90)
    p.add_argument("--max-top-share", type=float, default=0.60)
    p.add_argument("--min-n-eff", type=float, default=3.0)
    p.add_argument("--min-delete2-pass-rate", type=float, default=0.80)
    p.add_argument("--frontier-max-single-drop-inflation", type=float, default=2.10)
    p.add_argument("--frontier-max-top-share", type=float, default=0.80)
    p.add_argument("--frontier-min-n-eff", type=float, default=1.50)
    args = p.parse_args()

    run_audit(
        experiment_csv=Path(args.experiment_csv),
        covariance_csv=Path(args.covariance_csv),
        prior_bounds_csv=Path(args.prior_bounds_csv),
        loo_detail_csv=Path(args.loo_detail_csv),
        correlation_summary_json=Path(args.correlation_summary_json),
        output_dir=Path(args.output_dir),
        ci_level=float(args.ci_level),
        max_single_drop_inflation=float(args.max_single_drop_inflation),
        min_single_drop_pass_rate=float(args.min_single_drop_pass_rate),
        max_top_share=float(args.max_top_share),
        min_n_eff=float(args.min_n_eff),
        min_delete2_pass_rate=float(args.min_delete2_pass_rate),
        frontier_max_single_drop_inflation=float(args.frontier_max_single_drop_inflation),
        frontier_max_top_share=float(args.frontier_max_top_share),
        frontier_min_n_eff=float(args.frontier_min_n_eff),
    )


if __name__ == "__main__":
    main()
