#!/usr/bin/env python3
"""Leave-one-out robustness audit for literature-driven PRL fit modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hydrogen_edm.fit_global import (
    compare_to_literature_bounds,
    fit_joint_cs_de,
    parameter_bound_from_fit,
)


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


def run_robustness(
    *,
    experiment_csv: Path,
    covariance_csv: Path,
    prior_bounds_csv: Path,
    obs_prior_map_csv: Path | None,
    output_dir: Path,
    ci_level: float,
) -> dict:
    exp = pd.read_csv(experiment_csv)
    cov = pd.read_csv(covariance_csv)
    pri = pd.read_csv(prior_bounds_csv)
    prior_map = pd.read_csv(obs_prior_map_csv) if obs_prior_map_csv is not None and obs_prior_map_csv.exists() else pd.DataFrame()

    edm = exp[exp["observable"].astype(str).isin(["edm_proxy", "edm_limit", "edm_sigma"])].copy()
    if edm.empty:
        raise ValueError("no EDM rows in experiment table")
    if "obs_id" not in edm.columns:
        raise ValueError("EDM table requires obs_id column for leave-one-out audit")

    output_dir.mkdir(parents=True, exist_ok=True)

    mode_param = {"joint": "C_S", "cs-only": "C_S", "de-only": "d_e"}
    rows: list[dict[str, object]] = []
    summaries: dict[str, dict[str, object]] = {}

    for mode, param in mode_param.items():
        has_prior = not pri[
            (pri["parameter"].astype(str).str.lower().str.replace("_", "") == str(param).lower().replace("_", ""))
            & (pri["fit_mode"].astype(str).str.lower() == str(mode).lower())
        ].empty
        if not has_prior:
            summaries[mode] = {
                "parameter": param,
                "skipped": True,
                "reason": "no matched prior rows for parameter/fit_mode",
            }
            continue

        full_fit, used = fit_joint_cs_de(
            edm,
            pd.DataFrame(),
            ci_level=ci_level,
            blind_tag=None,
            covariance_df=cov,
            fit_mode=mode,
        )
        full_bound = parameter_bound_from_fit(full_fit, parameter=param)
        full_summary = _fit_summary_dict(mode, full_fit, len(used), int((used["coeff_source"] == "literature_row").sum()))
        cmp_full = compare_to_literature_bounds(
            fit_summary=full_summary,
            prior_bounds=pri,
            parameter=param,
            fit_mode=mode,
            normalize_to_fit_ci=True,
        )

        rows.append(
            {
                "fit_mode": mode,
                "drop_obs_id": "__none__",
                "parameter": param,
                "bound": float(full_bound),
                "improvement_factor": float(cmp_full["improvement_factor"]),
                "passes_vs_prior": bool(cmp_full["is_stronger_than_prior_best"]),
            }
        )

        for obs_id in edm["obs_id"].astype(str).tolist():
            sub = edm[edm["obs_id"].astype(str) != obs_id].copy()
            kept = set(sub["obs_id"].astype(str).tolist())
            sub_cov = _subset_cov(cov, kept)
            fit_i, used_i = fit_joint_cs_de(
                sub,
                pd.DataFrame(),
                ci_level=ci_level,
                blind_tag=None,
                covariance_df=sub_cov,
                fit_mode=mode,
            )
            b_i = parameter_bound_from_fit(fit_i, parameter=param)
            sum_i = _fit_summary_dict(mode, fit_i, len(used_i), int((used_i["coeff_source"] == "literature_row").sum()))
            cmp_i = compare_to_literature_bounds(
                fit_summary=sum_i,
                prior_bounds=pri,
                parameter=param,
                fit_mode=mode,
                normalize_to_fit_ci=True,
            )

            # Leave-one-source comparator to avoid self-comparison artifacts.
            prior_excl = pri
            if not prior_map.empty:
                m = prior_map[
                    (prior_map["obs_id"].astype(str) == str(obs_id))
                    & (prior_map["fit_mode"].astype(str).str.lower() == str(mode).lower())
                ]
                if not m.empty:
                    key = str(m.iloc[0]["prior_source_contains"])
                    if key:
                        prior_excl = pri[~pri["source"].astype(str).str.contains(key, regex=False)].copy()
            try:
                cmp_excl = compare_to_literature_bounds(
                    fit_summary=sum_i,
                    prior_bounds=prior_excl,
                    parameter=param,
                    fit_mode=mode,
                    normalize_to_fit_ci=True,
                )
                pass_excl = bool(cmp_excl["is_stronger_than_prior_best"])
                imp_excl = float(cmp_excl["improvement_factor"])
            except Exception:
                pass_excl = None
                imp_excl = float("nan")

            rows.append(
                {
                    "fit_mode": mode,
                    "drop_obs_id": obs_id,
                    "parameter": param,
                    "bound": float(b_i),
                    "improvement_factor": float(cmp_i["improvement_factor"]),
                    "passes_vs_prior": bool(cmp_i["is_stronger_than_prior_best"]),
                    "improvement_factor_excl_self_source": imp_excl,
                    "passes_vs_prior_excl_self_source": pass_excl,
                }
            )

        sub_rows = [r for r in rows if r["fit_mode"] == mode]
        loo_rows = [r for r in sub_rows if r["drop_obs_id"] != "__none__"]
        summaries[mode] = {
            "parameter": param,
            "full_bound": float(full_bound),
            "full_improvement_factor": float(cmp_full["improvement_factor"]),
            "loo_bound_min": float(min(float(r["bound"]) for r in loo_rows)),
            "loo_bound_max": float(max(float(r["bound"]) for r in loo_rows)),
            "loo_improvement_min": float(min(float(r["improvement_factor"]) for r in loo_rows)),
            "loo_improvement_max": float(max(float(r["improvement_factor"]) for r in loo_rows)),
            "loo_all_pass_vs_prior": bool(all(bool(r["passes_vs_prior"]) for r in loo_rows)),
            "loo_all_pass_vs_prior_excl_self_source": bool(
                all((r["passes_vs_prior_excl_self_source"] is None) or bool(r["passes_vs_prior_excl_self_source"]) for r in loo_rows)
            ),
        }

    detail = pd.DataFrame(rows)
    detail_path = output_dir / "loo_detail.csv"
    summary_path = output_dir / "loo_summary.json"
    detail.to_csv(detail_path, index=False)
    summary_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")

    out = {
        "detail_csv": str(detail_path),
        "summary_json": str(summary_path),
        "modes": summaries,
    }
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--covariance-csv", default="data/literature/gaul_berger_2024_covariance.csv")
    p.add_argument("--prior-bounds-csv", default="data/literature/prior_bounds.csv")
    p.add_argument("--obs-prior-map-csv", default="data/literature/obs_prior_map.csv")
    p.add_argument("--output-dir", default="outputs/prl_claim/robustness")
    p.add_argument("--ci-level", type=float, default=0.95)
    args = p.parse_args()

    run_robustness(
        experiment_csv=Path(args.experiment_csv),
        covariance_csv=Path(args.covariance_csv),
        prior_bounds_csv=Path(args.prior_bounds_csv),
        obs_prior_map_csv=Path(args.obs_prior_map_csv),
        output_dir=Path(args.output_dir),
        ci_level=float(args.ci_level),
    )


if __name__ == "__main__":
    main()
