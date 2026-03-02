"""RPA-like correlation layer for CPV coefficients.

This is a controlled correction model for uncertainty-aware pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import FINE_STRUCTURE_ALPHA


@dataclass(frozen=True)
class RPAModel:
    cs_strength: float = 1.9
    de_strength: float = 2.2
    valence_boost: float = 0.20


@dataclass(frozen=True)
class RPACorrection:
    k_cs: float
    k_de: float
    f_cs: float
    f_de: float


def rpa_factors(z_nuc: float, n_valence: int, model: RPAModel = RPAModel()) -> tuple[float, float]:
    za = float(z_nuc) * FINE_STRUCTURE_ALPHA
    n_eff = max(float(n_valence), 1.0)
    boost = 1.0 + model.valence_boost / n_eff
    f_cs = 1.0 + model.cs_strength * (za**2) * boost
    f_de = 1.0 + model.de_strength * (za**2) * boost
    return float(f_cs), float(f_de)


def apply_rpa(k_cs_dhf: float, k_de_dhf: float, z_nuc: float, n_valence: int, model: RPAModel = RPAModel()) -> RPACorrection:
    f_cs, f_de = rpa_factors(z_nuc=z_nuc, n_valence=n_valence, model=model)
    return RPACorrection(k_cs=float(k_cs_dhf * f_cs), k_de=float(k_de_dhf * f_de), f_cs=f_cs, f_de=f_de)


def apply_rpa_dataframe(df: pd.DataFrame, model: RPAModel = RPAModel()) -> pd.DataFrame:
    required = {"z_nuc", "n_valence", "k_cs_dhf", "k_de_dhf"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns for RPA application: {sorted(missing)}")

    rows = []
    for _, row in df.iterrows():
        c = apply_rpa(
            k_cs_dhf=float(row["k_cs_dhf"]),
            k_de_dhf=float(row["k_de_dhf"]),
            z_nuc=float(row["z_nuc"]),
            n_valence=int(row["n_valence"]),
            model=model,
        )
        out = dict(row)
        out.update({
            "k_cs_rpa": c.k_cs,
            "k_de_rpa": c.k_de,
            "rpa_factor_cs": c.f_cs,
            "rpa_factor_de": c.f_de,
        })
        rows.append(out)
    return pd.DataFrame(rows)


def rpa_fractional_size(df: pd.DataFrame) -> float:
    if "rpa_factor_cs" not in df.columns:
        return float("nan")
    frac = np.abs(df["rpa_factor_cs"].to_numpy(float) - 1.0)
    return float(np.median(frac))
