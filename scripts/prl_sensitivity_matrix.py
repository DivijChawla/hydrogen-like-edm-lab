#!/usr/bin/env python3
"""Build an experiment-level sensitivity matrix from leave-one-out fit results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load_labels(experiment_csv: Path) -> dict[str, str]:
    exp = pd.read_csv(experiment_csv)
    if "obs_id" not in exp.columns:
        return {}
    if "system" in exp.columns:
        return {str(r["obs_id"]): str(r["system"]) for _, r in exp.iterrows()}
    return {str(r["obs_id"]): str(r["obs_id"]) for _, r in exp.iterrows()}


def run_sensitivity(
    *,
    loo_detail_csv: Path,
    experiment_csv: Path,
    fit_mode: str,
    output_csv: Path,
    output_matrix_fig: Path,
    output_bar_fig: Path,
    output_json: Path,
) -> dict:
    detail = pd.read_csv(loo_detail_csv)
    d = detail[detail["fit_mode"].astype(str) == str(fit_mode)].copy()
    if d.empty:
        raise ValueError(f"no rows for fit_mode='{fit_mode}' in {loo_detail_csv}")

    base_rows = d[d["drop_obs_id"].astype(str) == "__none__"]
    if base_rows.empty:
        raise ValueError("missing baseline row with drop_obs_id='__none__'")
    base = base_rows.iloc[0]
    base_bound = float(base["bound"])
    base_improve = float(base["improvement_factor"])

    loo = d[d["drop_obs_id"].astype(str) != "__none__"].copy()
    labels = _load_labels(experiment_csv)

    loo["obs_id"] = loo["drop_obs_id"].astype(str)
    loo["system"] = loo["obs_id"].map(lambda x: labels.get(x, x))
    loo["delta_bound"] = loo["bound"].astype(float) - base_bound
    loo["delta_bound_pct"] = 100.0 * loo["delta_bound"] / max(abs(base_bound), 1e-300)
    loo["delta_improvement"] = loo["improvement_factor"].astype(float) - base_improve
    loo["delta_improvement_pct"] = 100.0 * loo["delta_improvement"] / max(abs(base_improve), 1e-300)
    loo["abs_delta_bound_pct"] = loo["delta_bound_pct"].abs()
    loo = loo.sort_values("abs_delta_bound_pct", ascending=False).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_matrix_fig.parent.mkdir(parents=True, exist_ok=True)
    output_bar_fig.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    loo.to_csv(output_csv, index=False)

    # Matrix plot (2 x N): bound shift (%) and improvement shift (%)
    cols = loo["system"].astype(str).tolist()
    pass_flag = loo["passes_vs_prior"].astype(bool).to_numpy()
    col_labels = [f"{c}{'' if p else '*'}" for c, p in zip(cols, pass_flag)]
    mat = np.vstack(
        [
            loo["delta_bound_pct"].to_numpy(float),
            loo["delta_improvement_pct"].to_numpy(float),
        ]
    )
    vmax = float(max(np.max(np.abs(mat)), 1e-9))

    fig, ax = plt.subplots(figsize=(max(8.0, 0.72 * len(cols)), 3.4))
    im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Delta bound (%)", "Delta improvement (%)"])
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_title(f"Experiment Sensitivity Matrix ({fit_mode})")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=8, color="black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("percent change")
    fig.text(
        0.01,
        0.01,
        "* marker on x-label: dropping that experiment loses prior-beating status",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output_matrix_fig, dpi=180)
    plt.close(fig)

    # Ranked bar chart for direct interpretability
    fig, ax = plt.subplots(figsize=(max(8.0, 0.72 * len(cols)), 3.6))
    x = np.arange(len(loo))
    colors = ["#b2182b" if not p else "#2166ac" for p in loo["passes_vs_prior"].astype(bool).tolist()]
    ax.bar(x, loo["delta_bound_pct"].to_numpy(float), color=colors)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}" for s in loo["system"].astype(str)], rotation=35, ha="right")
    ax.set_ylabel("Delta bound (%) when dropped")
    ax.set_title(f"Per-experiment contribution to bound ({fit_mode})")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_bar_fig, dpi=180)
    plt.close(fig)

    top = loo.head(3)[["obs_id", "system", "delta_bound_pct", "passes_vs_prior"]].to_dict(orient="records")
    payload = {
        "fit_mode": str(fit_mode),
        "baseline_bound": base_bound,
        "baseline_improvement_factor": base_improve,
        "num_experiments": int(len(loo)),
        "num_drops_that_fail_prior": int((loo["passes_vs_prior"] == False).sum()),
        "top_influential_drops": top,
        "sensitivity_csv": str(output_csv),
        "matrix_figure": str(output_matrix_fig),
        "bar_figure": str(output_bar_fig),
    }
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_csv}")
    print(f"Wrote {output_matrix_fig}")
    print(f"Wrote {output_bar_fig}")
    print(f"Wrote {output_json}")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--loo-detail-csv", default="outputs/prl_claim/robustness/loo_detail.csv")
    p.add_argument("--experiment-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--fit-mode", default="de-only", choices=["joint", "cs-only", "de-only"])
    p.add_argument("--output-csv", default="outputs/prl_claim/sensitivity/sensitivity_table_de_only.csv")
    p.add_argument(
        "--output-matrix-fig",
        default="outputs/prl_claim/sensitivity/figs/sensitivity_matrix_de_only.png",
    )
    p.add_argument(
        "--output-bar-fig",
        default="outputs/prl_claim/sensitivity/figs/sensitivity_bar_de_only.png",
    )
    p.add_argument("--output-json", default="outputs/prl_claim/sensitivity/sensitivity_summary_de_only.json")
    args = p.parse_args()

    run_sensitivity(
        loo_detail_csv=Path(args.loo_detail_csv),
        experiment_csv=Path(args.experiment_csv),
        fit_mode=str(args.fit_mode),
        output_csv=Path(args.output_csv),
        output_matrix_fig=Path(args.output_matrix_fig),
        output_bar_fig=Path(args.output_bar_fig),
        output_json=Path(args.output_json),
    )


if __name__ == "__main__":
    main()
