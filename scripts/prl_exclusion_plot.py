#!/usr/bin/env python3
"""Generate a PRL-style exclusion contour plot from joint (C_S, d_e) fit summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Delta-chi2 thresholds for 2 parameters.
DELTA_CHI2_2D = {
    "68%": 2.30,
    "90%": 4.61,
    "95%": 5.99,
}


def _ellipse_points(mu: np.ndarray, cov: np.ndarray, delta_chi2: float, n: int = 500) -> np.ndarray:
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    radii = np.sqrt(vals * delta_chi2)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    circle = np.vstack([np.cos(t), np.sin(t)])
    pts = (vecs @ (np.diag(radii) @ circle)).T + mu
    return pts


def build_plot(
    *,
    fit_summary_path: Path,
    prior_bounds_path: Path,
    output_png: Path,
    output_json: Path,
) -> None:
    fit_summary = json.loads(fit_summary_path.read_text(encoding="utf-8"))
    prior = pd.read_csv(prior_bounds_path)

    fit = fit_summary["fit"]
    if str(fit.get("fit_mode", "")).lower() != "joint":
        raise ValueError("exclusion plot requires joint fit summary")

    mu = np.array([float(fit["c_s_hat"]), float(fit["d_e_hat"])], dtype=float)
    cov = np.array(
        [
            [float(fit["c_s_sigma"]) ** 2, float(fit["cov_csd"])],
            [float(fit["cov_csd"]), float(fit["d_e_sigma"]) ** 2],
        ],
        dtype=float,
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    colors = {"68%": "#1f77b4", "90%": "#ff7f0e", "95%": "#2ca02c"}
    contour_payload: dict[str, dict[str, float]] = {}
    for label, dchi2 in DELTA_CHI2_2D.items():
        pts = _ellipse_points(mu, cov, dchi2)
        ax.plot(pts[:, 0], pts[:, 1], lw=2.0, color=colors[label], label=f"{label} CL")
        contour_payload[label] = {"delta_chi2": float(dchi2)}

    ax.scatter([mu[0]], [mu[1]], s=35, color="black", zorder=5, label="Best fit")

    prior_cs = prior[(prior["parameter"].str.lower().str.replace("_", "") == "cs") & (prior["fit_mode"].str.lower() == "joint")]
    prior_de = prior[(prior["parameter"].str.lower().str.replace("_", "") == "de") & (prior["fit_mode"].str.lower() == "joint")]

    if not prior_cs.empty:
        b = float(prior_cs["bound"].astype(float).min())
        ax.axvline(+b, color="#7f7f7f", lw=1.5, ls="--", label="Prior |C_S| (joint)")
        ax.axvline(-b, color="#7f7f7f", lw=1.5, ls="--")
    if not prior_de.empty:
        b = float(prior_de["bound"].astype(float).min())
        ax.axhline(+b, color="#bcbd22", lw=1.5, ls=":", label="Prior |d_e| (joint)")
        ax.axhline(-b, color="#bcbd22", lw=1.5, ls=":")

    ax.set_xlabel(r"$C_S$")
    ax.set_ylabel(r"$d_e$ [e cm]")
    ax.set_title("Joint EDM Exclusion Contours (Gaussian Likelihood, Analytic GLS)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)

    payload = {
        "fit_summary_path": str(fit_summary_path),
        "prior_bounds_path": str(prior_bounds_path),
        "plot_path": str(output_png),
        "fit_mode": "joint",
        "best_fit": {"c_s_hat": float(mu[0]), "d_e_hat": float(mu[1])},
        "covariance": {"var_c_s": float(cov[0, 0]), "var_d_e": float(cov[1, 1]), "cov_csd": float(cov[0, 1])},
        "contours": contour_payload,
        "method": "Generalized least squares with explicit covariance; no likelihood-free inference or black-box ML.",
    }
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_png}")
    print(f"Wrote {output_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-summary", default="outputs/prl_claim/global_fit.json")
    parser.add_argument("--prior-bounds", default="data/literature/prior_bounds.csv")
    parser.add_argument("--output-fig", default="paper/figs/prl_exclusion_joint.png")
    parser.add_argument("--output-json", default="outputs/prl_claim/exclusion_plot_summary.json")
    args = parser.parse_args()

    build_plot(
        fit_summary_path=Path(args.fit_summary),
        prior_bounds_path=Path(args.prior_bounds),
        output_png=Path(args.output_fig),
        output_json=Path(args.output_json),
    )


if __name__ == "__main__":
    main()
