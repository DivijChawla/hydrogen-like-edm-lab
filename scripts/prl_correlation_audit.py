#!/usr/bin/env python3
"""Correlation-sensitivity audit for direct EDM constraints (ACME I/II + HfF+)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.fit_global import compare_to_literature_bounds, fit_joint_cs_de, parameter_bound_from_fit


def _build_covariance_rows(
    exp: pd.DataFrame,
    rho_tho_hff: float,
    rho_acme12: float,
    rho_acme1_hff: float,
) -> pd.DataFrame:
    sigma = {str(r["obs_id"]): float(r["sigma_d"]) for _, r in exp.iterrows()}
    pairs = []

    if "acme2_tho" in sigma and "hff_jila" in sigma:
        c = float(rho_tho_hff) * sigma["acme2_tho"] * sigma["hff_jila"]
        pairs.append({"obs_id_i": "acme2_tho", "obs_id_j": "hff_jila", "covariance": c})
        pairs.append({"obs_id_i": "hff_jila", "obs_id_j": "acme2_tho", "covariance": c})

    if "acme1_tho" in sigma and "acme2_tho" in sigma:
        c = float(rho_acme12) * sigma["acme1_tho"] * sigma["acme2_tho"]
        pairs.append({"obs_id_i": "acme1_tho", "obs_id_j": "acme2_tho", "covariance": c})
        pairs.append({"obs_id_i": "acme2_tho", "obs_id_j": "acme1_tho", "covariance": c})

    if "acme1_tho" in sigma and "hff_jila" in sigma:
        c = float(rho_acme1_hff) * sigma["acme1_tho"] * sigma["hff_jila"]
        pairs.append({"obs_id_i": "acme1_tho", "obs_id_j": "hff_jila", "covariance": c})
        pairs.append({"obs_id_i": "hff_jila", "obs_id_j": "acme1_tho", "covariance": c})

    return pd.DataFrame(pairs)


def _build_covariance_matrix(exp: pd.DataFrame, cov_rows: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    obs = exp["obs_id"].astype(str).tolist()
    idx = {o: i for i, o in enumerate(obs)}
    sigma = exp["sigma_d"].to_numpy(float)
    cov = np.diag(sigma * sigma)
    for _, row in cov_rows.iterrows():
        oi = str(row["obs_id_i"])
        oj = str(row["obs_id_j"])
        if oi not in idx or oj not in idx:
            continue
        i = idx[oi]
        j = idx[oj]
        cov[i, j] += float(row["covariance"])
    cov = 0.5 * (cov + cov.T)
    return cov, obs


def _min_eigenvalue(mat: np.ndarray) -> float:
    if mat.size == 0:
        return 0.0
    eig = np.linalg.eigvalsh(mat)
    return float(np.min(eig))


def run_audit(
    *,
    experiment_csv: Path,
    prior_csv: Path,
    output_dir: Path,
    ci_level: float,
    enforce_psd: bool,
) -> dict:
    exp = pd.read_csv(experiment_csv)
    pri = pd.read_csv(prior_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rho_tho_hff_grid = [0.0, 0.25, 0.50, 0.75, 0.90]
    rho_acme12_grid = [0.0, 0.25, 0.50]
    rho_acme1_hff_grid = [0.0, 0.25, 0.50]

    rows = []
    for r1h in rho_acme1_hff_grid:
        for r12 in rho_acme12_grid:
            for rthf in rho_tho_hff_grid:
                cov = _build_covariance_rows(exp, rho_tho_hff=rthf, rho_acme12=r12, rho_acme1_hff=r1h)
                cov_mat, _ = _build_covariance_matrix(exp, cov)
                min_eig = _min_eigenvalue(cov_mat)
                valid_psd = bool(min_eig >= -1e-18)
                if enforce_psd and not valid_psd:
                    rows.append(
                        {
                            "rho_tho_hff": float(rthf),
                            "rho_acme12": float(r12),
                            "rho_acme1_hff": float(r1h),
                            "valid_psd": False,
                            "cov_min_eig": float(min_eig),
                            "d_e_bound": float("nan"),
                            "improvement_factor": float("nan"),
                            "passes_vs_prior": False,
                            "prior_best": float("nan"),
                        }
                    )
                    continue

                fit, used = fit_joint_cs_de(
                    exp,
                    pd.DataFrame(),
                    ci_level=ci_level,
                    blind_tag=None,
                    covariance_df=cov,
                    fit_mode="de-only",
                )
                b = parameter_bound_from_fit(fit, parameter="d_e")
                summary = {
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
                    "rows_used": int(len(used)),
                    "rows_with_literature_coeff": int((used["coeff_source"] == "literature_row").sum()),
                    "rows_with_model_coeff": 0,
                }
                cmp = compare_to_literature_bounds(
                    fit_summary=summary,
                    prior_bounds=pri,
                    parameter="d_e",
                    fit_mode="de-only",
                    normalize_to_fit_ci=True,
                )
                rows.append(
                    {
                        "rho_tho_hff": float(rthf),
                        "rho_acme12": float(r12),
                        "rho_acme1_hff": float(r1h),
                        "valid_psd": bool(valid_psd),
                        "cov_min_eig": float(min_eig),
                        "d_e_bound": float(b),
                        "improvement_factor": float(cmp["improvement_factor"]),
                        "passes_vs_prior": bool(cmp["is_stronger_than_prior_best"]),
                        "prior_best": float(cmp["prior_best"]),
                    }
                )

    df = pd.DataFrame(rows).sort_values(["rho_acme1_hff", "rho_acme12", "rho_tho_hff"]).reset_index(drop=True)
    valid_df = df[df["valid_psd"] == True].copy()
    detail_csv = output_dir / "correlation_scan.csv"
    df.to_csv(detail_csv, index=False)

    fig, axes = plt.subplots(1, len(rho_acme1_hff_grid), figsize=(13.5, 4.2), sharey=True)
    if len(rho_acme1_hff_grid) == 1:
        axes = [axes]
    for ax, r1h in zip(axes, rho_acme1_hff_grid):
        for r12 in rho_acme12_grid:
            sub = valid_df[
                (valid_df["rho_acme1_hff"] == r1h) & (valid_df["rho_acme12"] == r12)
            ].sort_values("rho_tho_hff")
            if sub.empty:
                continue
            ax.plot(
                sub["rho_tho_hff"].to_numpy(float),
                sub["d_e_bound"].to_numpy(float),
                marker="o",
                lw=2,
                label=rf"$\rho_{{ACME1,ACME2}}={r12:.2f}$",
            )
        if not valid_df.empty:
            ax.axhline(
                float(valid_df["prior_best"].iloc[0]),
                color="k",
                ls="--",
                lw=1.2,
                label="Best prior (95%-normalized)",
            )
        ax.set_xlabel(r"$\rho_{ACME2,HfF+}$")
        ax.set_title(rf"$\rho_{{ACME1,HfF+}}={r1h:.2f}$")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"$|d_e|$ bound [e cm]")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Direct-EDM Correlation Sensitivity Audit", y=0.99)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig_path = fig_dir / "de_bound_vs_correlation.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    if valid_df.empty:
        all_pass = False
        worst_improve = float("nan")
        best_improve = float("nan")
        worst_row: dict[str, object] = {}
        pass_fraction = float("nan")
        low_corr_summary = {
            "threshold_abs_rho": 0.25,
            "num_points": 0,
            "all_pass_vs_prior": False,
            "best_improvement_factor": float("nan"),
            "worst_improvement_factor": float("nan"),
        }
    else:
        all_pass = bool(valid_df["passes_vs_prior"].all())
        worst_improve = float(valid_df["improvement_factor"].min())
        best_improve = float(valid_df["improvement_factor"].max())
        worst_row = valid_df.loc[valid_df["improvement_factor"].idxmin()].to_dict()
        pass_fraction = float((valid_df["passes_vs_prior"] == True).mean())
        low = valid_df[
            (valid_df["rho_tho_hff"].abs() <= 0.25)
            & (valid_df["rho_acme12"].abs() <= 0.25)
            & (valid_df["rho_acme1_hff"].abs() <= 0.25)
        ].copy()
        if low.empty:
            low_corr_summary = {
                "threshold_abs_rho": 0.25,
                "num_points": 0,
                "all_pass_vs_prior": False,
                "best_improvement_factor": float("nan"),
                "worst_improvement_factor": float("nan"),
            }
        else:
            low_corr_summary = {
                "threshold_abs_rho": 0.25,
                "num_points": int(len(low)),
                "all_pass_vs_prior": bool(low["passes_vs_prior"].all()),
                "best_improvement_factor": float(low["improvement_factor"].max()),
                "worst_improvement_factor": float(low["improvement_factor"].min()),
            }

    summary = {
        "ci_level": float(ci_level),
        "detail_csv": str(detail_csv),
        "figure": str(fig_path),
        "rho_tho_hff_grid": rho_tho_hff_grid,
        "rho_acme12_grid": rho_acme12_grid,
        "rho_acme1_hff_grid": rho_acme1_hff_grid,
        "enforce_psd": bool(enforce_psd),
        "num_total_scan_points": int(len(df)),
        "num_valid_psd_points": int(len(valid_df)),
        "num_invalid_psd_points": int((df["valid_psd"] == False).sum()),
        "all_pass_vs_prior": bool(all_pass),
        "pass_fraction_vs_prior": pass_fraction,
        "worst_improvement_factor": worst_improve,
        "best_improvement_factor": best_improve,
        "worst_row": worst_row,
        "low_correlation_regime": low_corr_summary,
    }
    summary_json = output_dir / "correlation_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {detail_csv}")
    print(f"Wrote {fig_path}")
    print(f"Wrote {summary_json}")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-csv", default="data/literature/direct_edm_measurements.csv")
    p.add_argument("--prior-csv", default="data/literature/prior_bounds.csv")
    p.add_argument("--output-dir", default="outputs/prl_claim/correlation_audit")
    p.add_argument("--ci-level", type=float, default=0.95)
    p.add_argument("--enforce-psd", action="store_true", default=True)
    p.add_argument("--no-enforce-psd", dest="enforce_psd", action="store_false")
    args = p.parse_args()
    run_audit(
        experiment_csv=Path(args.experiment_csv),
        prior_csv=Path(args.prior_csv),
        output_dir=Path(args.output_dir),
        ci_level=float(args.ci_level),
        enforce_psd=bool(args.enforce_psd),
    )


if __name__ == "__main__":
    main()
