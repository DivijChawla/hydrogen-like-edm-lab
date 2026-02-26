#!/usr/bin/env python3
"""Build a short text PDF report from current outputs (dependency-free)."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_scan(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(lines: list[str]) -> bytes:
    y_start = 800
    line_step = 14

    stream_lines = ["BT", "/F1 10 Tf", f"72 {y_start} Td", "14 TL"]
    for line in lines:
        stream_lines.append(f"({_pdf_escape(line)}) Tj")
        stream_lines.append("T*")
    stream_lines.append("ET")

    content_stream = "\n".join(stream_lines).encode("latin-1", errors="replace")

    objects: list[bytes] = []
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    objects.append(
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
        b"endobj\n"
    )
    objects.append(
        b"4 0 obj\n"
        + f"<< /Length {len(content_stream)} >>\n".encode("ascii")
        + b"stream\n"
        + content_stream
        + b"\nendstream\nendobj\n"
    )
    objects.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    out = bytearray()
    out.extend(b"%PDF-1.4\n")
    offsets = [0]

    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_start = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    out.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")
    )

    return bytes(out)


def build_lines(validation: dict, figures: dict, scan_rows: list[dict[str, str]]) -> list[str]:
    conv = figures["figures"]["pt_convergence"]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "Hydrogen-like EDM Lab - Short Report",
        "Project 1 portfolio artifact for INTURN 26-2",
        "",
        "Goal:",
        "Demonstrate matrix-element + perturbation workflow with validation discipline.",
        "",
        "Validation:",
        f"- selection-rule violations: {validation['selection_rule_violations']}",
        f"- n=2 Stark max abs error: {validation['n2_stark_max_abs_error']:.3e}",
        f"- alpha(1s) bound-only: {validation['alpha_1s_discrete']:.6f}",
        f"- alpha(1s) exact: {validation['alpha_1s_exact']:.6f}",
        "",
        "CP/T-odd toy signal:",
        f"- final perturbative EDM proxy: {conv['final_d_pert']} a.u.",
        f"- final diagonalized EDM proxy: {conv['final_d_diag']} a.u.",
        "",
        "Convergence table (n_max, perturbative, diagonalized):",
    ]

    for row in scan_rows:
        lines.append(
            f"  {row['n_max']}, {row['edm_perturbative']}, {row['edm_diagonalized']}"
        )

    lines.extend(
        [
            "",
            "Notes:",
            "- This repository is a toy-model methodology pipeline.",
            "- Not yet a full relativistic many-body EDM analysis.",
            "- Relativistic one-electron hierarchy/ablation audit: outputs/relativistic_ablation/",
            "- Surrogate many-body correction-layer audit: outputs/manybody_surrogate_ablation/",
            "- Effective-radius collapse audit: outputs/effective_radius_collapse/",
            "- Dirac-SPS crossover audit: outputs/dirac_sps_crossover_claim/",
            "- Blind synthetic inference audit: outputs/inference_blind_audit/",
            "- Figures: paper/figs/*.png; full writeup: paper/report.md",
            "",
            f"Generated: {stamp}",
        ]
    )

    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="paper/report.pdf")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_pdf = (root / args.output).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    validation = _load_json(root / "outputs" / "validation.json")
    figures = _load_json(root / "outputs" / "figures.json")
    scan_rows = _load_scan(root / "outputs" / "pt_basis_scan.csv")

    lines = build_lines(validation, figures, scan_rows)
    pdf_data = _build_pdf_bytes(lines)
    out_pdf.write_bytes(pdf_data)

    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()
