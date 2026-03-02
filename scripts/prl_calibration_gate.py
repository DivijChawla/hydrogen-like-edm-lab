#!/usr/bin/env python3
"""Calibration gate: recover direct prior bounds in legacy single-row mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from hydrogen_edm.fit_global import legacy_single_parameter_bound


def _match_obs_id(source: str, mapping: pd.DataFrame) -> str | None:
    s = str(source)
    for _, row in mapping.iterrows():
        needle = str(row["source_contains"])
        if needle and needle in s:
            return str(row["obs_id"])
    return None


def run_gate(
    *,
    experiments_csv: Path,
    prior_bounds_csv: Path,
    map_csv: Path,
    rel_tolerance: float,
    output_json: Path,
    output_csv: Path,
) -> dict:
    exp = pd.read_csv(experiments_csv)
    pri = pd.read_csv(prior_bounds_csv)
    mp = pd.read_csv(map_csv)

    exp = exp.copy()
    if "obs_id" not in exp.columns:
        raise ValueError("experiments table must contain obs_id")
    if "sigma_d" not in exp.columns:
        raise ValueError("experiments table must contain sigma_d")
    if "k_de_lit" not in exp.columns:
        raise ValueError("experiments table must contain k_de_lit")

    pri_dir = pri[(pri["parameter"].astype(str).str.lower().str.replace("_", "") == "de") & (pri["fit_mode"].astype(str) == "de-only")]
    rows: list[dict[str, object]] = []

    for _, p in pri_dir.iterrows():
        src = str(p["source"])
        obs_id = _match_obs_id(src, mp)
        if obs_id is None:
            rows.append(
                {
                    "source": src,
                    "obs_id": "",
                    "status": "no_mapping",
                    "prior_bound": float(p["bound"]),
                    "legacy_bound": float("nan"),
                    "rel_error": float("nan"),
                    "pass": False,
                }
            )
            continue

        r = exp[exp["obs_id"].astype(str) == obs_id]
        if r.empty:
            rows.append(
                {
                    "source": src,
                    "obs_id": obs_id,
                    "status": "missing_obs",
                    "prior_bound": float(p["bound"]),
                    "legacy_bound": float("nan"),
                    "rel_error": float("nan"),
                    "pass": False,
                }
            )
            continue

        rr = r.iloc[0]
        sigma = float(rr["sigma_d"])
        coeff = float(rr["k_de_lit"])
        ci = float(p["ci_level"])
        b_prior = float(p["bound"])
        b_leg = legacy_single_parameter_bound(sigma_obs=sigma, coeff=coeff, ci_level=ci)
        rel = abs(b_leg - b_prior) / max(abs(b_prior), 1e-300)
        ok = rel <= float(rel_tolerance)
        rows.append(
            {
                "source": src,
                "obs_id": obs_id,
                "status": "ok",
                "prior_bound": b_prior,
                "legacy_bound": b_leg,
                "rel_error": rel,
                "pass": bool(ok),
            }
        )

    detail = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output_csv, index=False)

    all_pass = bool((detail["pass"] == True).all()) if not detail.empty else False
    payload = {
        "rel_tolerance": float(rel_tolerance),
        "all_pass": all_pass,
        "num_rows": int(len(detail)),
        "num_pass": int((detail["pass"] == True).sum()) if not detail.empty else 0,
        "num_fail": int((detail["pass"] == False).sum()) if not detail.empty else 0,
        "detail_csv": str(output_csv),
        "rows": detail.to_dict(orient="records"),
    }
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_csv}")
    print(f"Wrote {output_json}")
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiments-csv", default="data/literature/gaul_berger_2024_former_experiments.csv")
    p.add_argument("--prior-bounds-csv", default="data/literature/prior_bounds.csv")
    p.add_argument("--map-csv", default="data/literature/calibration_map.csv")
    p.add_argument("--rel-tolerance", type=float, default=0.20)
    p.add_argument("--output-json", default="outputs/prl_claim/calibration_gate.json")
    p.add_argument("--output-csv", default="outputs/prl_claim/calibration_gate_detail.csv")
    args = p.parse_args()

    run_gate(
        experiments_csv=Path(args.experiments_csv),
        prior_bounds_csv=Path(args.prior_bounds_csv),
        map_csv=Path(args.map_csv),
        rel_tolerance=float(args.rel_tolerance),
        output_json=Path(args.output_json),
        output_csv=Path(args.output_csv),
    )


if __name__ == "__main__":
    main()
