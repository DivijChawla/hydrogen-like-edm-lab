#!/usr/bin/env python3
"""Deterministic validation runner for benchmark outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hydrogen_edm.basis_nonrel import build_nlm_basis
from hydrogen_edm.observables import (
    n2_stark_numeric_shifts,
    polarizability_1s_discrete,
    polarizability_1s_exact,
    stark_n2_expected_shifts,
)
from hydrogen_edm.operators import build_z_matrix


def run() -> dict:
    # Selection-rule scan
    basis_rules = build_nlm_basis(n_max=4, z_nuc=1)
    z_rules = build_z_matrix(basis_rules)
    nz = np.argwhere(np.abs(z_rules) > 1e-12)
    bad = 0
    for i, j in nz:
        if i == j:
            continue
        si = basis_rules.states[i]
        sj = basis_rules.states[j]
        if si.m != sj.m or abs(si.l - sj.l) != 1:
            bad += 1

    # Polarizability benchmark
    basis_pol = build_nlm_basis(n_max=14, z_nuc=1)
    z_pol = build_z_matrix(basis_pol)
    alpha_discrete = polarizability_1s_discrete(basis_pol, z_pol)
    alpha_exact = polarizability_1s_exact(1)

    # n=2 Stark benchmark
    e_field = 1e-4
    shifts_numeric = n2_stark_numeric_shifts(e_field, z_nuc=1)
    shifts_expected = stark_n2_expected_shifts(e_field, z_nuc=1)

    return {
        "selection_rule_violations": int(bad),
        "alpha_1s_discrete": float(alpha_discrete),
        "alpha_1s_exact": float(alpha_exact),
        "alpha_missing_continuum": float(alpha_exact - alpha_discrete),
        "n2_stark_numeric": shifts_numeric.tolist(),
        "n2_stark_expected": shifts_expected.tolist(),
        "n2_stark_max_abs_error": float(np.max(np.abs(shifts_numeric - shifts_expected))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    payload = run()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
