#!/usr/bin/env python3
"""Find minimum future direct-eEDM program required to pass strict hard-gate style metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hydrogen_edm.fit_global import compare_to_literature_bounds, fit_joint_cs_de, parameter_bound_from_fit


def _subset_cov(cov: pd.DataFrame, kept_ids: set[str]) -> pd.DataFrame:
    if cov.empty:
        return cov
    m = cov["obs_id_i"].astype(str).isin(kept_ids) & cov["obs_id_j"].astype(str).isin(kept_ids)
    return cov.loc[m].copy()


def _build_covariance(used: pd.DataFrame, covariance_df: pd.DataFrame) -> np.ndarray:
    stat = used["stat_err"].to_numpy(float)
    syst = used["syst_err"].to_numpy(float)
    c = np.diag(stat * stat + syst * syst)
    if "obs_id" in used.columns and not covariance_df.empty:
        idx = {str(v): i for i, v in enumerate(used["obs_id"].astype(str).tolist())}
        for _, row in covariance_df.iterrows():
            oi = str(row["obs_id_i"])
            oj = str(row["obs_id_j"])
            if oi not in idx or oj not in idx:
                continue
            i, j = idx[oi], idx[oj]
            cij = float(row["covariance"])
            if i == j:
                c[i, i] += cij
            else:
                c[i, j] += cij
                c[j, i] += cij
    return 0.5 * (c + c.T)


def _info_metrics(used: pd.DataFrame, cov_df: pd.DataFrame) -> tuple[float, float]:
    c = _build_covariance(used, cov_df)
    scale = max(float(np.max(np.abs(c))), 1e-300)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p = np.linalg.pinv(c / scale, rcond=1e-30) / scale
    k = used["k_de"].to_numpy(float)
    contrib = np.abs(k * (p @ k))
    s = float(np.sum(contrib))
    if s <= 0.0:
        return (1.0, 0.0)
    w = contrib / s
    return (float(np.max(w)), float(1.0 / np.sum(w * w)))


def _fit_summary_obj(fit, rows_used: int, rows_lit: int) -> dict:
    return {
        "fit": {
            "c_s_hat": float(fit.c_s_hat),
            "d_e_hat": float(fit.d_e_hat),
            "c_s_sigma": float(fit.c_s_sigma),
            "d_e_sigma": float(fit.d_e_sigma),
            "cov_csd": float(fit.cov_csd),
            "chi2": float(fit.chi2),
            "ndof": int(fit.ndof),
            "ci_level": float(fit.ci_level),
            "fit_mode": "de-only",
        },
        "rows_used": int(rows_used),
        "rows_with_literature_coeff": int(rows_lit),
        "rows_with_model_coeff": 0,
    }


def _scenario_tables(
    exp0: pd.DataFrame, cov0: pd.DataFrame, n_future: int, sigma_future: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    extra_rows = []
    for i in range(n_future):
        obs_id = f"future_{i+1:02d}"
        extra_rows.append(
            {
                "obs_id": obs_id,
                "system": f"Future{i+1:02d}",
                "observable": "edm_proxy",
                "value": 0.0,
                "stat_err": float(sigma_future),
                "syst_err": 0.0,
                "corr_group": f"future_indep_{i+1:02d}",
                "source": "forecast",
                "k_de_lit": 1.0,
                "k_cs_lit": 0.0,
            }
        )
    exp = pd.concat([exp0, pd.DataFrame(extra_rows)], ignore_index=True)
    return exp, cov0.copy()


def run_program_scan(
    *,
    experiment_csv: Path,
    covariance_csv: Path,
    prior_bounds_csv: Path,
    output_dir: Path,
    ci_level: float,
    n_future_max: int,
    sigma_min: float,
    sigma_max: float,
    n_sigma: int,
    max_single_drop_inflation: float,
    max_top_share: float,
    min_n_eff: float,
) -> dict:
    exp0 = pd.read_csv(experiment_csv)
    cov0 = pd.read_csv(covariance_csv)
    pri = pd.read_csv(prior_bounds_csv)
    sigmas = np.geomspace(float(sigma_min), float(sigma_max), int(n_sigma))

    rows: list[dict[str, object]] = []
    for n_future in range(1, int(n_future_max) + 1):
        for s in sigmas:
            exp, cov = _scenario_tables(exp0, cov0, n_future=n_future, sigma_future=float(s))

            fit, used = fit_joint_cs_de(
                exp,
                pd.DataFrame(),
                ci_level=ci_level,
                blind_tag=None,
                covariance_df=cov,
                fit_mode="de-only",
            )
            bound = float(parameter_bound_from_fit(fit, parameter="d_e"))
            summary = _fit_summary_obj(fit, len(used), int((used["coeff_source"] == "literature_row").sum()))
            cmp = compare_to_literature_bounds(
                fit_summary=summary,
                prior_bounds=pri,
                parameter="d_e",
                fit_mode="de-only",
                normalize_to_fit_ci=True,
            )

            ids = used["obs_id"].astype(str).tolist()
            worst_infl = 0.0
            all_pass = True
            for oid in ids:
                sub = exp[exp["obs_id"].astype(str) != oid].copy()
                kept = set(sub["obs_id"].astype(str).tolist())
                sub_cov = _subset_cov(cov, kept)
                fi, ui = fit_joint_cs_de(
                    sub,
                    pd.DataFrame(),
                    ci_level=ci_level,
                    blind_tag=None,
                    covariance_df=sub_cov,
                    fit_mode="de-only",
                )
                bi = float(parameter_bound_from_fit(fi, parameter="d_e"))
                worst_infl = max(worst_infl, bi / max(bound, 1e-300))
                si = _fit_summary_obj(fi, len(ui), int((ui["coeff_source"] == "literature_row").sum()))
                ci = compare_to_literature_bounds(
                    fit_summary=si,
                    prior_bounds=pri,
                    parameter="d_e",
                    fit_mode="de-only",
                    normalize_to_fit_ci=True,
                )
                all_pass = all_pass and bool(ci["is_stronger_than_prior_best"])

            top_share, n_eff = _info_metrics(used, cov)
            pass_like = bool(
                cmp["is_stronger_than_prior_best"]
                and all_pass
                and (worst_infl <= max_single_drop_inflation)
                and (top_share <= max_top_share)
                and (n_eff >= min_n_eff)
            )
            rows.append(
                {
                    "n_future": int(n_future),
                    "sigma_future": float(s),
                    "bound_de": bound,
                    "improvement_factor": float(cmp["improvement_factor"]),
                    "single_drop_all_pass": bool(all_pass),
                    "worst_single_drop_inflation": float(worst_infl),
                    "top_share": float(top_share),
                    "n_eff": float(n_eff),
                    "program_pass": bool(pass_like),
                }
            )

    df = pd.DataFrame(rows).sort_values(["n_future", "sigma_future"]).reset_index(drop=True)
    passes = df[df["program_pass"] == True].copy()

    if passes.empty:
        best = None
        min_n = None
    else:
        min_n = int(passes["n_future"].min())
        best_row = passes[passes["n_future"] == min_n].sort_values("sigma_future", ascending=False).iloc[0]
        best = {
            "n_future": int(best_row["n_future"]),
            "sigma_future": float(best_row["sigma_future"]),
            "bound_de": float(best_row["bound_de"]),
            "improvement_factor": float(best_row["improvement_factor"]),
            "worst_single_drop_inflation": float(best_row["worst_single_drop_inflation"]),
            "top_share": float(best_row["top_share"]),
            "n_eff": float(best_row["n_eff"]),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    table_csv = output_dir / "program_requirement_scan.csv"
    out_json = output_dir / "program_requirement_summary.json"
    df.to_csv(table_csv, index=False)
    payload = {
        "ci_level": float(ci_level),
        "thresholds": {
            "max_single_drop_inflation": float(max_single_drop_inflation),
            "max_top_share": float(max_top_share),
            "min_n_eff": float(min_n_eff),
        },
        "num_points": int(len(df)),
        "any_passing_program": bool(not passes.empty),
        "minimum_n_future_for_pass": min_n,
        "best_minimum_program": best,
        "table_csv": str(table_csv),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {table_csv}")
    print(f"Wrote {out_json}")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--covariance-csv", default="data/literature/gaul_berger_2024_covariance.csv")
    p.add_argument("--prior-bounds-csv", default="data/literature/prior_bounds.csv")
    p.add_argument("--output-dir", default="outputs/prl_claim/forecast")
    p.add_argument("--ci-level", type=float, default=0.95)
    p.add_argument("--n-future-max", type=int, default=8)
    p.add_argument("--sigma-min", type=float, default=5e-31)
    p.add_argument("--sigma-max", type=float, default=8e-30)
    p.add_argument("--n-sigma", type=int, default=40)
    p.add_argument("--max-single-drop-inflation", type=float, default=1.25)
    p.add_argument("--max-top-share", type=float, default=0.60)
    p.add_argument("--min-n-eff", type=float, default=3.0)
    args = p.parse_args()

    run_program_scan(
        experiment_csv=Path(args.experiment_csv),
        covariance_csv=Path(args.covariance_csv),
        prior_bounds_csv=Path(args.prior_bounds_csv),
        output_dir=Path(args.output_dir),
        ci_level=float(args.ci_level),
        n_future_max=int(args.n_future_max),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        n_sigma=int(args.n_sigma),
        max_single_drop_inflation=float(args.max_single_drop_inflation),
        max_top_share=float(args.max_top_share),
        min_n_eff=float(args.min_n_eff),
    )


if __name__ == "__main__":
    main()
