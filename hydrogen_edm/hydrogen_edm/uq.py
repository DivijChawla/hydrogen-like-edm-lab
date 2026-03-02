"""Uncertainty-quantification helpers for PRL-track claim gating."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class UncertaintyBreakdown:
    total_frac: float
    dominant_component: str
    components: dict[str, float]


def rss_total(components: dict[str, float]) -> float:
    vals = np.array([max(float(v), 0.0) for v in components.values()], dtype=float)
    return float(np.sqrt(np.sum(vals * vals)))


def dominant_component(components: dict[str, float]) -> str:
    if not components:
        return "none"
    return max(components, key=lambda k: float(components[k]))


def build_uncertainty_breakdown(components: dict[str, float]) -> UncertaintyBreakdown:
    tot = rss_total(components)
    dom = dominant_component(components)
    return UncertaintyBreakdown(total_frac=tot, dominant_component=dom, components={k: float(v) for k, v in components.items()})


def blind_scale(tag: str, amplitude: float = 0.08) -> float:
    """Deterministic multiplicative blind factor in [1-amplitude, 1+amplitude]."""

    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()
    u = int(digest[:16], 16) / float(16**16 - 1)
    return float(1.0 + amplitude * (2.0 * u - 1.0))


def summarize_from_coeff_scan(df: pd.DataFrame) -> UncertaintyBreakdown:
    required = {"system", "nuclear_model", "n_max", "k_cs_final", "k_cs_dhf", "k_cs_rpa"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns for UQ summary: {sorted(missing)}")

    if "correlation_level" in df.columns:
        level_priority = {"mbpt2": 0, "rpa": 1, "dhf": 2}
        work = df.copy()
        work["_level_priority"] = work["correlation_level"].map(level_priority).fillna(99).astype(int)
        work = (
            work.sort_values(["system", "nuclear_model", "n_max", "_level_priority"], ascending=[True, True, True, True])
            .groupby(["system", "nuclear_model", "n_max"], as_index=False)
            .first()
        )
    else:
        work = df.copy()

    # Basis spread from highest-vs-lowest n_max per system/model.
    basis_terms = []
    for _, grp in work.groupby(["system", "nuclear_model"]):
        sub = grp.sort_values("n_max")
        y = sub["k_cs_final"].to_numpy(float)
        if y.size < 2:
            continue
        basis_terms.append(abs(y[-1] - y[0]) / max(abs(y[-1]), 1e-30))
    basis_frac = float(np.median(basis_terms)) if basis_terms else 0.0

    # Nuclear-model spread at max n_max.
    nuclear_terms = []
    for _, grp in work.groupby(["system", "n_max"]):
        vals = grp["k_cs_final"].to_numpy(float)
        if vals.size < 2:
            continue
        nuclear_terms.append(np.max(vals) - np.min(vals))
        den = max(np.median(np.abs(vals)), 1e-30)
        nuclear_terms[-1] = float(nuclear_terms[-1] / den)
    nuclear_frac = float(np.median(nuclear_terms)) if nuclear_terms else 0.0

    # Correlation truncation proxy: magnitude of MBPT correction and estimated order-3 residual.
    corr2_arr = np.abs(work["k_cs_final"].to_numpy(float) - work["k_cs_rpa"].to_numpy(float)) / np.maximum(
        np.abs(work["k_cs_final"].to_numpy(float)), 1e-30
    )
    corr2 = float(np.nanmedian(corr2_arr))
    corr3_arr = np.maximum(work.get("mbpt_order3_frac_est", pd.Series([0.0])).to_numpy(float), 0.0)
    corr3 = float(np.nanmedian(corr3_arr))

    # Numerical integration/fit model placeholders kept explicit.
    components = {
        "basis_truncation": float(basis_frac),
        "nuclear_model": float(nuclear_frac),
        "correlation_truncation": float(np.nan_to_num(corr2, nan=0.0) + np.nan_to_num(corr3, nan=0.0)),
        "numerical_quadrature": 0.015,
        "fit_model": 0.020,
    }
    return build_uncertainty_breakdown(components)


def write_uq_report(path: str, report: UncertaintyBreakdown) -> None:
    payload = {
        "total_frac": report.total_frac,
        "dominant_component": report.dominant_component,
        "components": report.components,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
