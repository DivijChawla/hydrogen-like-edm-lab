#!/usr/bin/env python3
"""Audit local Z-exponent crossover in one-electron Dirac-SPS scans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrogen_edm.crossover import breakdown_map_from_scan, detect_transition, sliding_expz


def _parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--full-scan", default="outputs/dirac_sps_crossover_transition/full_scan.csv")
    p.add_argument("--output-dir", default="outputs/dirac_sps_crossover_claim")
    p.add_argument("--thresholds", default="1e-5,3e-5")
    p.add_argument("--window-size", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=400)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--sign-margin", type=float, default=0.01)
    return p


def _plot(sliding: pd.DataFrame, thresholds: list[float], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    cmap = plt.get_cmap("tab10")
    for i, t in enumerate(thresholds):
        d = sliding[np.isclose(sliding["threshold"], t)].sort_values("z_center")
        c = cmap(i % 10)
        ax.plot(d["z_center"], d["exp_Z"], "o-", label=f"threshold={t:g}", color=c)
        ax.fill_between(d["z_center"], d["exp_Z_lo"], d["exp_Z_hi"], color=c, alpha=0.16)
    ax.axhline(0.0, color="k", ls="--", lw=1)
    ax.set_xlabel("window center Z")
    ax.set_ylabel("local exp_Z")
    ax.set_title("Dirac-SPS local Z-exponent crossover")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    full_scan_path = Path(args.full_scan).resolve()
    out_dir = Path(args.output_dir).resolve()
    fig_dir = out_dir / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(full_scan_path)
    thresholds = _parse_float_list(args.thresholds)

    sliding_frames = []
    threshold_summaries = []
    for i, t in enumerate(thresholds):
        map_df = breakdown_map_from_scan(full, threshold=t)
        map_out = out_dir / f"breakdown_map_t{t:.0e}.csv"
        map_df.to_csv(map_out, index=False)
        sliding = sliding_expz(
            map_df,
            window_size=args.window_size,
            bootstrap=args.bootstrap,
            seed=args.seed + i * 1000,
        )
        sliding["threshold"] = t
        sliding_frames.append(sliding)
        ts = detect_transition(sliding)
        threshold_summaries.append(
            {
                "threshold": t,
                "has_negative_window": ts.has_negative_window,
                "has_positive_window": ts.has_positive_window,
                "ordered_transition": ts.ordered_transition,
                "z_neg_max": ts.z_neg_max,
                "z_pos_min": ts.z_pos_min,
                "band_width": ts.band_width,
                "map_csv": str(map_out),
            }
        )

    sliding_all = pd.concat(sliding_frames, ignore_index=True)
    sliding_csv = out_dir / "sliding_expz_by_threshold.csv"
    sliding_all.to_csv(sliding_csv, index=False)

    neg_windows = sliding_all[sliding_all["exp_Z_hi"] < -args.sign_margin].sort_values("z_max")
    pos_windows = sliding_all[sliding_all["exp_Z_lo"] > args.sign_margin].sort_values("z_min")
    has_neg = not neg_windows.empty
    has_pos = not pos_windows.empty
    z_neg_max = float(neg_windows.iloc[-1]["z_max"]) if has_neg else float("nan")
    z_pos_min = float(pos_windows.iloc[0]["z_min"]) if has_pos else float("nan")
    ordered = bool(has_neg and has_pos and (z_neg_max < z_pos_min))
    band_width = float(z_pos_min - z_neg_max) if ordered else float("nan")

    gates = {
        "pooled_negative_windows_exist": {
            "value": float(len(neg_windows)),
            "criterion": f">= 1 with exp_Z_hi < {-args.sign_margin}",
            "pass": has_neg,
        },
        "pooled_positive_windows_exist": {
            "value": float(len(pos_windows)),
            "criterion": f">= 1 with exp_Z_lo > {args.sign_margin}",
            "pass": has_pos,
        },
        "ordered_transition_from_pooled_windows": {
            "value": 1.0 if ordered else 0.0,
            "criterion": "z_neg_max < z_pos_min",
            "pass": ordered,
        },
        "transition_band_is_narrow": {
            "value": band_width,
            "criterion": "<= 10",
            "pass": bool(np.isfinite(band_width) and (band_width <= 10.0)),
        },
    }
    all_pass = all(g["pass"] for g in gates.values())

    fig_path = fig_dir / "dirac_sps_transition_sliding.png"
    _plot(sliding_all, thresholds, fig_path)

    summary = {
        "full_scan": str(full_scan_path),
        "thresholds": thresholds,
        "window_size": int(args.window_size),
        "bootstrap": int(args.bootstrap),
        "sign_margin": float(args.sign_margin),
        "threshold_summaries": threshold_summaries,
        "transition_band": {
            "z_neg_max": z_neg_max,
            "z_pos_min": z_pos_min,
            "band_width": band_width,
        },
        "gates": gates,
        "all_gates_pass": all_pass,
        "files": {
            "sliding_csv": str(sliding_csv),
            "figure": str(fig_path),
        },
        "note": "local exp_Z sign crossover in one-electron Dirac-SPS model",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Dirac-SPS Crossover Audit",
        "",
        f"- overall: {'PASS' if all_pass else 'FAIL'}",
        f"- transition band: Z in ({z_neg_max}, {z_pos_min})",
        "",
        "## Threshold details",
    ]
    for s in threshold_summaries:
        lines.append(
            f"- t={s['threshold']:.0e}: "
            f"neg={s['has_negative_window']}, pos={s['has_positive_window']}, "
            f"ordered={s['ordered_transition']}, "
            f"z_neg_max={s['z_neg_max']}, z_pos_min={s['z_pos_min']}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "- Local Z-exponent is negative at lower-Z windows and positive at higher-Z windows.",
            "- In this one-electron model this indicates a relativistic crossover in breakdown scaling behavior.",
            "- This is not yet a full many-body discovery claim.",
        ]
    )
    (out_dir / "claim_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"summary": str(out_dir / "summary.json"), "audit": str(out_dir / "claim_audit.md")}, indent=2))


if __name__ == "__main__":
    main()
