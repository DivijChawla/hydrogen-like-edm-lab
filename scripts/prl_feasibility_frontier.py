#!/usr/bin/env python3
"""Exhaustive feasibility frontier for de-only public SOTA claim robustness."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hydrogen_edm.fit_global import compare_to_literature_bounds, fit_joint_cs_de, parameter_bound_from_fit


def _subset_cov(cov: pd.DataFrame, kept_ids: set[str]) -> pd.DataFrame:
    if cov.empty:
        return cov
    mask = cov["obs_id_i"].astype(str).isin(kept_ids) & cov["obs_id_j"].astype(str).isin(kept_ids)
    return cov.loc[mask].copy()


def _fit_summary(fit_obj, used: pd.DataFrame) -> dict:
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
            "fit_mode": "de-only",
        },
        "rows_used": int(len(used)),
        "rows_with_literature_coeff": int((used["coeff_source"] == "literature_row").sum()),
        "rows_with_model_coeff": 0,
    }


def _information_metrics(used: pd.DataFrame, covariance_df: pd.DataFrame) -> tuple[float, float]:
    used = used.reset_index(drop=True)
    stat = used["stat_err"].to_numpy(float)
    syst = used["syst_err"].to_numpy(float)
    c = np.diag(stat * stat + syst * syst)

    id_to_idx = {str(v): i for i, v in enumerate(used["obs_id"].astype(str).tolist())}
    for _, row in covariance_df.iterrows():
        oi = str(row["obs_id_i"])
        oj = str(row["obs_id_j"])
        if oi not in id_to_idx or oj not in id_to_idx:
            continue
        i = id_to_idx[oi]
        j = id_to_idx[oj]
        cov_ij = float(row["covariance"])
        if i == j:
            c[i, i] += cov_ij
        else:
            c[i, j] += cov_ij
            c[j, i] += cov_ij
    c = 0.5 * (c + c.T)
    scale = max(float(np.max(np.abs(c))), 1e-300)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p = np.linalg.pinv(c / scale, rcond=1e-30) / scale
    k = used["k_de"].to_numpy(float)
    contrib = k * (p @ k)
    pos = np.clip(contrib, 0.0, None)
    w = pos if float(np.sum(pos)) > 0.0 else np.abs(contrib)
    wsum = float(np.sum(w))
    if wsum <= 0.0:
        return 1.0, 0.0
    share = w / wsum
    top_share = float(np.max(share))
    n_eff = float(1.0 / np.sum(np.square(share)))
    return top_share, n_eff


def run_frontier(
    *,
    experiment_csv: Path,
    covariance_csv: Path,
    prior_bounds_csv: Path,
    output_dir: Path,
    ci_level: float,
    min_subset_size: int,
    strict_max_single_drop_inflation: float,
    strict_min_single_drop_pass_rate: float,
    strict_max_top_share: float,
    strict_min_n_eff: float,
    strict_min_delete2_pass_rate: float,
    frontier_max_single_drop_inflation: float,
    frontier_max_top_share: float,
    frontier_min_n_eff: float,
) -> dict:
    exp = pd.read_csv(experiment_csv)
    cov = pd.read_csv(covariance_csv)
    pri = pd.read_csv(prior_bounds_csv)

    ids = exp["obs_id"].astype(str).tolist()
    rows: list[dict[str, object]] = []

    for r in range(max(2, int(min_subset_size)), len(ids) + 1):
        for combo in itertools.combinations(ids, r):
            kept = set(combo)
            sub = exp[exp["obs_id"].astype(str).isin(kept)].copy()
            sub_cov = _subset_cov(cov, kept)

            fit, used = fit_joint_cs_de(
                sub,
                pd.DataFrame(),
                ci_level=ci_level,
                blind_tag=None,
                covariance_df=sub_cov,
                fit_mode="de-only",
            )
            bound = float(parameter_bound_from_fit(fit, parameter="d_e"))
            cmp_full = compare_to_literature_bounds(
                fit_summary=_fit_summary(fit, used),
                prior_bounds=pri,
                parameter="d_e",
                fit_mode="de-only",
                normalize_to_fit_ci=True,
            )
            pass_prior = bool(cmp_full["is_stronger_than_prior_best"])
            improve = float(cmp_full["improvement_factor"])

            # Single-drop checks.
            drop_rows: list[tuple[float, bool]] = []
            for d in combo:
                kept_d = set(combo) - {d}
                sub_d = exp[exp["obs_id"].astype(str).isin(kept_d)].copy()
                cov_d = _subset_cov(cov, kept_d)
                fit_d, used_d = fit_joint_cs_de(
                    sub_d,
                    pd.DataFrame(),
                    ci_level=ci_level,
                    blind_tag=None,
                    covariance_df=cov_d,
                    fit_mode="de-only",
                )
                b_d = float(parameter_bound_from_fit(fit_d, parameter="d_e"))
                cmp_d = compare_to_literature_bounds(
                    fit_summary=_fit_summary(fit_d, used_d),
                    prior_bounds=pri,
                    parameter="d_e",
                    fit_mode="de-only",
                    normalize_to_fit_ci=True,
                )
                drop_rows.append((b_d, bool(cmp_d["is_stronger_than_prior_best"])))

            worst_single_infl = float(max(b for b, _ in drop_rows) / max(bound, 1e-300))
            single_pass_rate = float(sum(1 for _, ok in drop_rows if ok) / max(len(drop_rows), 1))

            # Delete-2 checks.
            del2_ok: list[bool] = []
            if len(combo) >= 3:
                for a, b in itertools.combinations(combo, 2):
                    kept_2 = set(combo) - {a, b}
                    if not kept_2:
                        continue
                    sub_2 = exp[exp["obs_id"].astype(str).isin(kept_2)].copy()
                    cov_2 = _subset_cov(cov, kept_2)
                    fit_2, used_2 = fit_joint_cs_de(
                        sub_2,
                        pd.DataFrame(),
                        ci_level=ci_level,
                        blind_tag=None,
                        covariance_df=cov_2,
                        fit_mode="de-only",
                    )
                    cmp_2 = compare_to_literature_bounds(
                        fit_summary=_fit_summary(fit_2, used_2),
                        prior_bounds=pri,
                        parameter="d_e",
                        fit_mode="de-only",
                        normalize_to_fit_ci=True,
                    )
                    del2_ok.append(bool(cmp_2["is_stronger_than_prior_best"]))
            delete2_pass_rate = float(sum(1 for ok in del2_ok if ok) / max(len(del2_ok), 1))

            top_share, n_eff = _information_metrics(used, sub_cov)

            strict_ok = bool(
                pass_prior
                and single_pass_rate >= float(strict_min_single_drop_pass_rate)
                and worst_single_infl <= float(strict_max_single_drop_inflation)
                and delete2_pass_rate >= float(strict_min_delete2_pass_rate)
                and top_share <= float(strict_max_top_share)
                and n_eff >= float(strict_min_n_eff)
            )
            frontier_ok = bool(
                pass_prior
                and single_pass_rate >= float(strict_min_single_drop_pass_rate)
                and worst_single_infl <= float(frontier_max_single_drop_inflation)
                and delete2_pass_rate >= float(strict_min_delete2_pass_rate)
                and top_share <= float(frontier_max_top_share)
                and n_eff >= float(frontier_min_n_eff)
            )

            rows.append(
                {
                    "subset_size": int(len(combo)),
                    "obs_ids": ",".join(combo),
                    "bound": bound,
                    "improvement_factor": improve,
                    "pass_prior": pass_prior,
                    "single_drop_pass_rate": single_pass_rate,
                    "worst_single_drop_inflation": worst_single_infl,
                    "delete2_pass_rate": delete2_pass_rate,
                    "top_share": top_share,
                    "n_eff": n_eff,
                    "strict_sota_pass": strict_ok,
                    "frontier_sota_pass": frontier_ok,
                }
            )

    df = pd.DataFrame(rows)
    df_sota = df[df["pass_prior"] == True].copy()
    df_core = df_sota[
        (df_sota["single_drop_pass_rate"] >= float(strict_min_single_drop_pass_rate))
        & (df_sota["delete2_pass_rate"] >= float(strict_min_delete2_pass_rate))
    ].copy()
    if df_sota.empty:
        raise ValueError("no SOTA-improving subsets found; cannot build feasibility frontier")
    if df_core.empty:
        df_core = df_sota.copy()

    strict_sota_feasible = bool((df["strict_sota_pass"] == True).any())
    frontier_sota_feasible = bool((df["frontier_sota_pass"] == True).any())

    # Data-imposed feasibility boundaries inside the SOTA core region.
    min_infl = float(df_core["worst_single_drop_inflation"].min())
    min_top = float(df_core["top_share"].min())
    max_neff = float(df_core["n_eff"].max())

    best_bound_row = df_sota.loc[df_sota["bound"].idxmin()].to_dict()
    min_top_row = df_core.loc[df_core["top_share"].idxmin()].to_dict()
    min_infl_row = df_core.loc[df_core["worst_single_drop_inflation"].idxmin()].to_dict()
    max_neff_row = df_core.loc[df_core["n_eff"].idxmax()].to_dict()

    # Frontier-threshold feasibility calibration check.
    frontier_thresholds_feasible = bool(
        frontier_max_single_drop_inflation >= min_infl
        and frontier_max_top_share >= min_top
        and frontier_min_n_eff <= max_neff
    )
    frontier_slack = {
        "single_drop_inflation_slack": float(frontier_max_single_drop_inflation - min_infl),
        "top_share_slack": float(frontier_max_top_share - min_top),
        "n_eff_slack": float(max_neff - frontier_min_n_eff),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "subset_scan.csv"
    json_path = output_dir / "feasibility_summary.json"
    df.sort_values(["bound", "top_share"], ascending=[True, True]).to_csv(csv_path, index=False)

    payload = {
        "num_subsets_scanned": int(len(df)),
        "num_sota_subsets": int(len(df_sota)),
        "num_sota_core_subsets": int(len(df_core)),
        "strict_sota_feasible": strict_sota_feasible,
        "frontier_sota_feasible": frontier_sota_feasible,
        "strict_thresholds": {
            "max_single_drop_inflation": float(strict_max_single_drop_inflation),
            "min_single_drop_pass_rate": float(strict_min_single_drop_pass_rate),
            "max_top_share": float(strict_max_top_share),
            "min_n_eff": float(strict_min_n_eff),
            "min_delete2_pass_rate": float(strict_min_delete2_pass_rate),
        },
        "frontier_thresholds": {
            "max_single_drop_inflation": float(frontier_max_single_drop_inflation),
            "max_top_share": float(frontier_max_top_share),
            "min_n_eff": float(frontier_min_n_eff),
        },
        "data_imposed_frontier_floor": {
            "min_feasible_max_single_drop_inflation": min_infl,
            "min_feasible_max_top_share": min_top,
            "max_feasible_min_n_eff": max_neff,
        },
        "frontier_thresholds_feasible": frontier_thresholds_feasible,
        "frontier_threshold_slack": frontier_slack,
        "best_bound_subset": best_bound_row,
        "min_top_share_subset": min_top_row,
        "min_single_drop_inflation_subset": min_infl_row,
        "max_n_eff_subset": max_neff_row,
        "artifacts": {
            "subset_scan_csv": str(csv_path),
        },
    }

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(json.dumps(payload, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--covariance-csv", default="data/literature/gaul_berger_2024_covariance.csv")
    p.add_argument("--prior-bounds-csv", default="data/literature/prior_bounds.csv")
    p.add_argument("--output-dir", default="outputs/prl_claim/feasibility")
    p.add_argument("--ci-level", type=float, default=0.95)
    p.add_argument("--min-subset-size", type=int, default=3)

    p.add_argument("--strict-max-single-drop-inflation", type=float, default=1.25)
    p.add_argument("--strict-min-single-drop-pass-rate", type=float, default=0.90)
    p.add_argument("--strict-max-top-share", type=float, default=0.60)
    p.add_argument("--strict-min-n-eff", type=float, default=3.0)
    p.add_argument("--strict-min-delete2-pass-rate", type=float, default=0.80)

    p.add_argument("--frontier-max-single-drop-inflation", type=float, default=2.05)
    p.add_argument("--frontier-max-top-share", type=float, default=0.76)
    p.add_argument("--frontier-min-n-eff", type=float, default=1.57)
    args = p.parse_args()

    run_frontier(
        experiment_csv=Path(args.experiment_csv),
        covariance_csv=Path(args.covariance_csv),
        prior_bounds_csv=Path(args.prior_bounds_csv),
        output_dir=Path(args.output_dir),
        ci_level=float(args.ci_level),
        min_subset_size=int(args.min_subset_size),
        strict_max_single_drop_inflation=float(args.strict_max_single_drop_inflation),
        strict_min_single_drop_pass_rate=float(args.strict_min_single_drop_pass_rate),
        strict_max_top_share=float(args.strict_max_top_share),
        strict_min_n_eff=float(args.strict_min_n_eff),
        strict_min_delete2_pass_rate=float(args.strict_min_delete2_pass_rate),
        frontier_max_single_drop_inflation=float(args.frontier_max_single_drop_inflation),
        frontier_max_top_share=float(args.frontier_max_top_share),
        frontier_min_n_eff=float(args.frontier_min_n_eff),
    )


if __name__ == "__main__":
    main()
