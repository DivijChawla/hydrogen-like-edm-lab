"""Crossover analysis helpers for local Z-exponent extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def breakdown_map_from_scan(full_scan: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    """Build breakdown map by taking the largest coupling below a gap threshold."""

    required = {"Z", "sigma", "n_max", "rel_method_gap", "c_s"}
    missing = sorted(required - set(full_scan.columns))
    if missing:
        raise ValueError(f"full_scan missing columns: {missing}")

    rows: list[dict[str, float]] = []
    for (z, sigma, nmax), grp in full_scan.groupby(["Z", "sigma", "n_max"], as_index=False):
        ok = grp.loc[grp["rel_method_gap"] <= threshold, "c_s"]
        c_break = float(ok.max()) if not ok.empty else float("nan")
        rows.append(
            {
                "Z": float(z),
                "sigma": float(sigma),
                "n_max": float(nmax),
                "c_breakdown": c_break,
                "threshold": float(threshold),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["Z", "sigma", "n_max"]).reset_index(drop=True)


def fit_expz(
    map_df: pd.DataFrame,
    *,
    bootstrap: int = 400,
    seed: int = 7,
) -> dict[str, float]:
    """Fit local power-law c_break ~ Z^a sigma^b n_max^c and return exponent a."""

    d = map_df[np.isfinite(map_df["c_breakdown"]) & (map_df["c_breakdown"] > 0.0)].copy()
    if len(d) < 8:
        return {
            "exp_Z": float("nan"),
            "exp_Z_lo": float("nan"),
            "exp_Z_hi": float("nan"),
            "exp_sigma": float("nan"),
            "exp_nmax": float("nan"),
            "n_points": float(len(d)),
        }

    x = np.column_stack(
        [
            np.ones(len(d)),
            np.log(d["Z"].to_numpy(float)),
            np.log(d["sigma"].to_numpy(float)),
            np.log(d["n_max"].to_numpy(float)),
        ]
    )
    y = np.log(d["c_breakdown"].to_numpy(float))
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(max(1, int(bootstrap))):
        idx = rng.integers(0, len(d), size=len(d))
        b, *_ = np.linalg.lstsq(x[idx], y[idx], rcond=None)
        boots.append(b)
    b = np.asarray(boots, dtype=float)

    return {
        "exp_Z": float(beta[1]),
        "exp_Z_lo": float(np.quantile(b[:, 1], 0.05)),
        "exp_Z_hi": float(np.quantile(b[:, 1], 0.95)),
        "exp_sigma": float(beta[2]),
        "exp_nmax": float(beta[3]),
        "n_points": float(len(d)),
    }


def sliding_expz(
    map_df: pd.DataFrame,
    *,
    window_size: int,
    bootstrap: int = 400,
    seed: int = 7,
) -> pd.DataFrame:
    """Compute local exponent fits over consecutive Z windows."""

    z_values = sorted(np.unique(map_df["Z"].to_numpy(float)))
    if window_size < 2 or window_size > len(z_values):
        raise ValueError("window_size must be in [2, number of unique Z values]")

    rows: list[dict[str, float]] = []
    for i in range(len(z_values) - window_size + 1):
        z_window = z_values[i : i + window_size]
        sub = map_df[map_df["Z"].isin(z_window)].copy()
        fit = fit_expz(sub, bootstrap=bootstrap, seed=seed + i)
        rows.append(
            {
                "z_min": float(z_window[0]),
                "z_max": float(z_window[-1]),
                "z_center": float(np.mean(z_window)),
                **fit,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class TransitionSummary:
    has_negative_window: bool
    has_positive_window: bool
    ordered_transition: bool
    z_neg_max: float
    z_pos_min: float
    band_width: float


def detect_transition(sliding_df: pd.DataFrame) -> TransitionSummary:
    """Detect sign-separated negative and positive local exponent windows."""

    required = {"z_min", "z_max", "exp_Z_lo", "exp_Z_hi"}
    missing = sorted(required - set(sliding_df.columns))
    if missing:
        raise ValueError(f"sliding_df missing columns: {missing}")

    neg = sliding_df[sliding_df["exp_Z_hi"] < 0.0].sort_values("z_max")
    pos = sliding_df[sliding_df["exp_Z_lo"] > 0.0].sort_values("z_min")

    has_neg = not neg.empty
    has_pos = not pos.empty
    z_neg_max = float(neg.iloc[-1]["z_max"]) if has_neg else float("nan")
    z_pos_min = float(pos.iloc[0]["z_min"]) if has_pos else float("nan")
    ordered = bool(has_neg and has_pos and (z_neg_max < z_pos_min))
    band_width = float(z_pos_min - z_neg_max) if ordered else float("nan")

    return TransitionSummary(
        has_negative_window=has_neg,
        has_positive_window=has_pos,
        ordered_transition=ordered,
        z_neg_max=z_neg_max,
        z_pos_min=z_pos_min,
        band_width=band_width,
    )
