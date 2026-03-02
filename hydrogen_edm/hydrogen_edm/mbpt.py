"""MBPT-like correction and basis extrapolation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import FINE_STRUCTURE_ALPHA


@dataclass(frozen=True)
class MBPTModel:
    order2_strength_cs: float = 1.1
    order2_strength_de: float = 1.4
    order3_residual_frac: float = 0.35


@dataclass(frozen=True)
class MBPTCorrection:
    k_cs: float
    k_de: float
    f2_cs: float
    f2_de: float
    frac_order3_est: float


@dataclass(frozen=True)
class BasisExtrapolation:
    y_inf: float
    slope: float
    spread_frac: float
    stable: bool


def mbpt2_factors(z_nuc: float, model: MBPTModel = MBPTModel()) -> tuple[float, float]:
    za = float(z_nuc) * FINE_STRUCTURE_ALPHA
    f2_cs = 1.0 + model.order2_strength_cs * (za**3)
    f2_de = 1.0 + model.order2_strength_de * (za**3)
    return float(f2_cs), float(f2_de)


def apply_mbpt2(k_cs_rpa: float, k_de_rpa: float, z_nuc: float, model: MBPTModel = MBPTModel()) -> MBPTCorrection:
    f2_cs, f2_de = mbpt2_factors(z_nuc, model)
    k_cs = float(k_cs_rpa * f2_cs)
    k_de = float(k_de_rpa * f2_de)
    frac_o3 = float(model.order3_residual_frac * max(abs(f2_cs - 1.0), abs(f2_de - 1.0)))
    return MBPTCorrection(k_cs=k_cs, k_de=k_de, f2_cs=f2_cs, f2_de=f2_de, frac_order3_est=frac_o3)


def extrapolate_nmax(n_values: np.ndarray, y_values: np.ndarray) -> BasisExtrapolation:
    n = np.asarray(n_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if n.ndim != 1 or y.ndim != 1 or n.size != y.size or n.size < 2:
        raise ValueError("need at least two (n, y) points for extrapolation")
    x = 1.0 / (n * n)
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_inf = float(beta[0])
    slope = float(beta[1])
    spread = float(np.max(np.abs(y - y_inf)) / max(abs(y_inf), 1e-30))
    stable = bool(spread < 0.20)
    return BasisExtrapolation(y_inf=y_inf, slope=slope, spread_frac=spread, stable=stable)


def apply_mbpt_dataframe(df: pd.DataFrame, model: MBPTModel = MBPTModel()) -> pd.DataFrame:
    required = {"z_nuc", "k_cs_rpa", "k_de_rpa"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns for MBPT application: {sorted(missing)}")

    rows = []
    for _, row in df.iterrows():
        c = apply_mbpt2(
            k_cs_rpa=float(row["k_cs_rpa"]),
            k_de_rpa=float(row["k_de_rpa"]),
            z_nuc=float(row["z_nuc"]),
            model=model,
        )
        out = dict(row)
        out.update(
            {
                "k_cs_mbpt2": c.k_cs,
                "k_de_mbpt2": c.k_de,
                "mbpt2_factor_cs": c.f2_cs,
                "mbpt2_factor_de": c.f2_de,
                "mbpt_order3_frac_est": c.frac_order3_est,
            }
        )
        rows.append(out)
    return pd.DataFrame(rows)
