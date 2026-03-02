#!/usr/bin/env python3
"""Independent de-only GLS cross-check (separate algebra path)."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hydrogen_edm.fit_global import fit_joint_cs_de, parameter_bound_from_fit


def _subset_cov(cov: pd.DataFrame, kept_ids: set[str]) -> pd.DataFrame:
    if cov.empty:
        return cov
    mask = cov["obs_id_i"].astype(str).isin(kept_ids) & cov["obs_id_j"].astype(str).isin(kept_ids)
    return cov.loc[mask].copy()


def _build_covariance(used: pd.DataFrame, covariance_df: pd.DataFrame) -> np.ndarray:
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


def _independent_de_bound(used: pd.DataFrame, covariance_df: pd.DataFrame, ci_level: float) -> float:
    y = used["value"].to_numpy(float)
    k = used["k_de_lit"].to_numpy(float)
    c = _build_covariance(used, covariance_df)
    scale = max(float(np.max(np.abs(c))), 1e-300)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        p = np.linalg.pinv(c / scale, rcond=1e-30) / scale

    num = float(k.T @ p @ y)
    den = float(k.T @ p @ k)
    if den <= 0.0:
        raise ValueError("non-positive Fisher information in independent GLS")
    theta_hat = num / den
    sigma = (1.0 / den) ** 0.5

    # Keep in lockstep with package convention (95% CI => 1.95996398454 sigma).
    z95 = 1.959963984540054
    if abs(float(ci_level) - 0.95) > 1e-12:
        # Use normal quantile fallback for non-default CI.
        from scipy.stats import norm  # local import to keep script lightweight when default

        z = float(norm.ppf(0.5 + 0.5 * float(ci_level)))
    else:
        z = z95
    return abs(theta_hat) + z * sigma


def run_audit(
    *,
    experiment_csv: Path,
    covariance_csv: Path,
    output_json: Path,
    output_csv: Path,
    ci_level: float,
    rel_tol: float,
) -> dict:
    exp = pd.read_csv(experiment_csv)
    cov = pd.read_csv(covariance_csv)
    ids = exp["obs_id"].astype(str).tolist()

    rows: list[dict[str, object]] = []
    for drop_id in [None] + ids:
        if drop_id is None:
            sub = exp.copy()
            kept = set(ids)
            label = "__none__"
        else:
            sub = exp[exp["obs_id"].astype(str) != drop_id].copy()
            kept = set(sub["obs_id"].astype(str).tolist())
            label = str(drop_id)

        sub_cov = _subset_cov(cov, kept)
        fit_obj, used = fit_joint_cs_de(
            sub,
            pd.DataFrame(),
            ci_level=ci_level,
            blind_tag=None,
            covariance_df=sub_cov,
            fit_mode="de-only",
        )
        bound_primary = float(parameter_bound_from_fit(fit_obj, parameter="d_e"))
        bound_indep = float(_independent_de_bound(used, sub_cov, ci_level=ci_level))
        abs_diff = abs(bound_primary - bound_indep)
        rel_diff = abs_diff / max(abs(bound_primary), 1e-300)
        rows.append(
            {
                "drop_obs_id": label,
                "bound_primary": bound_primary,
                "bound_independent": bound_indep,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "pass_rel_tol": bool(rel_diff <= float(rel_tol)),
            }
        )

    df = pd.DataFrame(rows).sort_values("rel_diff", ascending=False).reset_index(drop=True)
    max_rel = float(df["rel_diff"].max()) if not df.empty else float("inf")
    all_pass = bool((df["pass_rel_tol"] == True).all()) if not df.empty else False

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    payload = {
        "ci_level": float(ci_level),
        "rel_tol": float(rel_tol),
        "num_cases": int(len(df)),
        "all_pass": all_pass,
        "max_rel_diff": max_rel,
        "worst_case": df.iloc[0].to_dict() if not df.empty else {},
        "detail_csv": str(output_csv),
    }
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_csv}")
    print(f"Wrote {output_json}")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--covariance-csv", default="data/literature/gaul_berger_2024_covariance.csv")
    p.add_argument("--output-json", default="outputs/prl_claim/independent_gls/independent_gls_summary.json")
    p.add_argument("--output-csv", default="outputs/prl_claim/independent_gls/independent_gls_detail.csv")
    p.add_argument("--ci-level", type=float, default=0.95)
    p.add_argument("--rel-tol", type=float, default=1e-10)
    args = p.parse_args()

    run_audit(
        experiment_csv=Path(args.experiment_csv),
        covariance_csv=Path(args.covariance_csv),
        output_json=Path(args.output_json),
        output_csv=Path(args.output_csv),
        ci_level=float(args.ci_level),
        rel_tol=float(args.rel_tol),
    )


if __name__ == "__main__":
    main()
