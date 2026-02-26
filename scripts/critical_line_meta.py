#!/usr/bin/env python3
"""Meta-analysis for the sigma critical-line law across datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _parse_phase_spec(text: str) -> list[tuple[str, Path]]:
    pairs = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"phase spec must be name=path, got: {item}")
        name, path = item.split("=", 1)
        pairs.append((name.strip(), Path(path.strip()).resolve()))
    if not pairs:
        raise ValueError("no phase inputs provided")
    return pairs


def _load_points(specs: list[tuple[str, Path]], require_ordered: bool) -> pd.DataFrame:
    rows = []
    for name, path in specs:
        df = pd.read_csv(path)
        if require_ordered and "ordered_transition" in df.columns:
            df = df[df["ordered_transition"] > 0.5].copy()
        df = df[np.isfinite(df["sigma_cross"]) & np.isfinite(df["z_cut"])].copy()
        for _, r in df.iterrows():
            rows.append(
                {
                    "dataset_id": name,
                    "z_cut": float(r["z_cut"]),
                    "sigma_cross": float(r["sigma_cross"]),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("no usable points after filtering")
    return out


def _design_common_slope(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    ids = sorted(df["dataset_id"].unique().tolist())
    ref = ids[0]
    cols = [np.ones(len(df)), df["z_cut"].to_numpy(float)]
    names = ["intercept_ref", "slope_common"]
    for ds in ids[1:]:
        cols.append((df["dataset_id"] == ds).to_numpy(float))
        names.append(f"delta_intercept_{ds}")
    return np.column_stack(cols), names


def _design_separate_slopes(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    ids = sorted(df["dataset_id"].unique().tolist())
    cols = []
    names = []
    for ds in ids:
        mask = (df["dataset_id"] == ds).to_numpy(float)
        cols.append(mask)
        names.append(f"intercept_{ds}")
        cols.append(mask * df["z_cut"].to_numpy(float))
        names.append(f"slope_{ds}")
    return np.column_stack(cols), names


def _fit_linear(X: np.ndarray, y: np.ndarray) -> dict[str, object]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    finite_rows = np.isfinite(y)
    finite_rows &= np.all(np.isfinite(X), axis=1)
    X = X[finite_rows]
    y = y[finite_rows]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    resid = y - pred
    rss = float(np.sum(resid * resid))
    n = len(y)
    k = X.shape[1]
    sigma2 = max(rss / max(n - k, 1), 1e-30)
    with np.errstate(all="ignore"):
        xtx = X.T @ X
        xtx_inv = np.linalg.pinv(xtx)
        cov = sigma2 * xtx_inv
        se = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    se = np.where(np.isfinite(se), se, float("nan"))
    aic = float(n * np.log(max(rss / n, 1e-30)) + 2 * k)
    bic = float(n * np.log(max(rss / n, 1e-30)) + k * np.log(n))
    return {
        "beta": beta,
        "se": se,
        "rss": rss,
        "aic": aic,
        "bic": bic,
        "n": n,
        "k": k,
    }


def _bootstrap_common_slope(df: pd.DataFrame, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    ids = sorted(df["dataset_id"].unique().tolist())
    groups = {ds: df[df["dataset_id"] == ds].copy().reset_index(drop=True) for ds in ids}
    for _ in range(max(1, n_boot)):
        parts = []
        for ds in ids:
            g = groups[ds]
            idx = rng.integers(0, len(g), size=len(g))
            parts.append(g.iloc[idx].copy())
        bdf = pd.concat(parts, ignore_index=True)
        X, _ = _design_common_slope(bdf)
        y = bdf["sigma_cross"].to_numpy(float)
        fit = _fit_linear(X, y)
        out.append(float(fit["beta"][1]))
    return np.asarray(out, dtype=float)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase-inputs",
        required=True,
        help="comma list: name=path_to_phase_summary.csv",
    )
    p.add_argument("--require-ordered", action="store_true")
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1701)
    p.add_argument("--output-dir", default="outputs/critical_line_meta")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = _parse_phase_spec(args.phase_inputs)
    df = _load_points(specs, require_ordered=bool(args.require_ordered))
    y = df["sigma_cross"].to_numpy(float)

    Xc, names_c = _design_common_slope(df)
    fc = _fit_linear(Xc, y)
    Xs, names_s = _design_separate_slopes(df)
    fs = _fit_linear(Xs, y)

    slope_boot = _bootstrap_common_slope(df, n_boot=args.bootstrap, seed=args.seed)
    slope = float(fc["beta"][1])
    slope_lo = float(np.quantile(slope_boot, 0.05))
    slope_hi = float(np.quantile(slope_boot, 0.95))

    delta_bic = float(fc["bic"] - fs["bic"])
    gates = {
        "common_slope_negative": {
            "value": slope_hi,
            "criterion": "< 0",
            "pass": bool(slope_hi < 0.0),
        },
        "common_slope_model_not_worse_than_separate": {
            "value": delta_bic,
            "criterion": "< 2 (BIC_common - BIC_separate)",
            "pass": bool(delta_bic < 2.0),
        },
    }
    all_pass = all(v["pass"] for v in gates.values())

    points_csv = out_dir / "meta_points.csv"
    df.to_csv(points_csv, index=False)

    summary = {
        "n_points": int(len(df)),
        "datasets": sorted(df["dataset_id"].unique().tolist()),
        "require_ordered": bool(args.require_ordered),
        "common_model": {
            "terms": names_c,
            "beta": [float(x) for x in fc["beta"]],
            "se": [float(x) for x in fc["se"]],
            "rss": float(fc["rss"]),
            "aic": float(fc["aic"]),
            "bic": float(fc["bic"]),
            "slope_bootstrap": {
                "mean": float(np.mean(slope_boot)),
                "lo": slope_lo,
                "hi": slope_hi,
            },
        },
        "separate_model": {
            "terms": names_s,
            "beta": [float(x) for x in fs["beta"]],
            "se": [float(x) for x in fs["se"]],
            "rss": float(fs["rss"]),
            "aic": float(fs["aic"]),
            "bic": float(fs["bic"]),
        },
        "delta_bic_common_minus_separate": delta_bic,
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "points": str(points_csv),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Critical-Line Meta Analysis",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        "",
        "## Common slope",
        f"- slope mean: {float(np.mean(slope_boot)):.6e}",
        f"- slope 90%: [{slope_lo:.6e}, {slope_hi:.6e}]",
        f"- BIC(common): {float(fc['bic']):.3f}",
        f"- BIC(separate): {float(fs['bic']):.3f}",
        f"- delta BIC (common-separate): {delta_bic:.3f}",
        "",
        "## Gates",
    ]
    for name, gate in gates.items():
        lines.append(
            f"- `{name}`: {'PASS' if gate['pass'] else 'FAIL'} "
            f"(value={gate['value']}; {gate['criterion']})"
        )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
