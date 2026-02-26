"""Helpers for profile-collapse analysis of breakdown boundaries."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .pt_profiles import convert_sigma_between_profiles


def _require_columns(df: pd.DataFrame, required: Iterable[str], *, name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def _ratio_columns(df: pd.DataFrame, *, ref_col: str, cmp_col: str) -> pd.DataFrame:
    out = df.copy()
    ref = out[ref_col].to_numpy(dtype=float)
    cmp = out[cmp_col].to_numpy(dtype=float)
    ratio = cmp / ref
    with np.errstate(divide="ignore", invalid="ignore"):
        abs_log10 = np.abs(np.log10(ratio))
    ratio[~np.isfinite(ratio)] = np.nan
    abs_log10[~np.isfinite(abs_log10)] = np.nan
    out["ratio"] = ratio
    out["abs_log10_ratio"] = abs_log10
    return out


def pair_breakdown_maps(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    join_cols: tuple[str, ...] = ("Z", "sigma", "n_max", "threshold"),
) -> pd.DataFrame:
    """Pair two breakdown maps on a common key and compute mismatch columns."""

    required = (*join_cols, "g_breakdown")
    _require_columns(reference, required, name="reference")
    _require_columns(comparison, required, name="comparison")

    merged = reference.merge(comparison, on=list(join_cols), suffixes=("_ref", "_cmp"))
    if merged.empty:
        raise ValueError("No paired rows found between reference and comparison breakdown maps")
    return _ratio_columns(merged, ref_col="g_breakdown_ref", cmp_col="g_breakdown_cmp")


def pair_breakdown_maps_rms_matched(
    gaussian: pd.DataFrame,
    yukawa_rms: pd.DataFrame,
    *,
    round_decimals: int = 6,
) -> pd.DataFrame:
    """
    Pair Gaussian and RMS-matched Yukawa breakdown maps by effective radius.

    Returns rows with explicit ``sigma_gaussian`` and ``sigma_yukawa`` columns.
    """

    required = ("Z", "sigma", "n_max", "threshold", "g_breakdown")
    _require_columns(gaussian, required, name="gaussian")
    _require_columns(yukawa_rms, required, name="yukawa_rms")

    g = gaussian.copy().rename(columns={"sigma": "sigma_gaussian", "g_breakdown": "g_breakdown_ref"})
    y = yukawa_rms.copy().rename(columns={"sigma": "sigma_yukawa", "g_breakdown": "g_breakdown_cmp"})

    g["sigma_yukawa_match"] = g["sigma_gaussian"].map(
        lambda s: convert_sigma_between_profiles(float(s), "gaussian", "yukawa")
    )
    g["sigma_yukawa_join"] = g["sigma_yukawa_match"].round(round_decimals)
    y["sigma_yukawa_join"] = y["sigma_yukawa"].round(round_decimals)

    merged = g.merge(
        y,
        on=["Z", "n_max", "threshold", "sigma_yukawa_join"],
        suffixes=("", "_y"),
    )
    if merged.empty:
        raise ValueError("No paired rows found for RMS-matched Gaussian/Yukawa maps")
    return _ratio_columns(merged, ref_col="g_breakdown_ref", cmp_col="g_breakdown_cmp")


def summarize_abs_log10_mismatch(values: np.ndarray) -> dict[str, float]:
    """Compute robust mismatch summary statistics."""

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {
            "n_pairs": 0.0,
            "mean_abs_log10_ratio": float("nan"),
            "median_abs_log10_ratio": float("nan"),
            "p90_abs_log10_ratio": float("nan"),
            "max_abs_log10_ratio": float("nan"),
        }
    return {
        "n_pairs": float(v.size),
        "mean_abs_log10_ratio": float(np.mean(v)),
        "median_abs_log10_ratio": float(np.median(v)),
        "p90_abs_log10_ratio": float(np.quantile(v, 0.90)),
        "max_abs_log10_ratio": float(np.max(v)),
    }
