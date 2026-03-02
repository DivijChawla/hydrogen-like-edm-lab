#!/usr/bin/env python3
"""Aggregate hard-claim gate for public SOTA statements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare-cs", default="outputs/prl_claim/literature_compare.json")
    p.add_argument("--compare-de", default="outputs/prl_claim/literature_compare_de.json")
    p.add_argument("--compare-de-only", default="outputs/prl_claim/literature_compare_de_only.json")
    p.add_argument("--audit-cs", default="outputs/prl_claim/sota_audit_cs.json")
    p.add_argument("--audit-de", default="outputs/prl_claim/sota_audit_de.json")
    p.add_argument("--audit-de-only", default="outputs/prl_claim/sota_audit_de_only.json")
    p.add_argument("--robustness", default="outputs/prl_claim/robustness/loo_summary.json")
    p.add_argument("--calibration", default="outputs/prl_claim/calibration_gate.json")
    p.add_argument("--correlation", default="outputs/prl_claim/correlation_audit/correlation_summary.json")
    p.add_argument("--defensibility", default="outputs/prl_claim/defensibility/defensibility_summary.json")
    p.add_argument("--feasibility", default=None)
    p.add_argument("--independent-audit", default=None)
    p.add_argument("--claim-track", default="de-only", choices=["de-only", "joint", "all"])
    p.add_argument("--defensibility-policy", default="strict", choices=["strict", "frontier"])
    p.add_argument("--output", default="outputs/prl_claim/hard_claim_gate.json")
    args = p.parse_args()

    cs = load_json(Path(args.compare_cs))
    dej = load_json(Path(args.compare_de))
    deo = load_json(Path(args.compare_de_only))
    acs = load_json(Path(args.audit_cs))
    adej = load_json(Path(args.audit_de))
    adeo = load_json(Path(args.audit_de_only))
    loo = load_json(Path(args.robustness))
    cal = load_json(Path(args.calibration))
    cor = load_json(Path(args.correlation))
    dpath = Path(args.defensibility)
    deff = load_json(dpath) if dpath.exists() else {}
    fpath = Path(args.feasibility) if args.feasibility is not None else None
    feas = load_json(fpath) if fpath is not None and fpath.exists() else None
    ipath = Path(args.independent_audit) if args.independent_audit is not None else None
    indep = load_json(ipath) if ipath is not None and ipath.exists() else None
    track = str(args.claim_track)
    dpolicy = str(args.defensibility_policy)

    cor_low = cor.get("low_correlation_regime", {})
    joint_loo = bool(
        loo.get("joint", {}).get(
            "loo_all_pass_vs_prior_excl_self_source",
            loo.get("joint", {}).get("loo_all_pass_vs_prior", False),
        )
    )
    de_loo = bool(
        loo.get("de-only", {}).get(
            "loo_all_pass_vs_prior_excl_self_source",
            loo.get("de-only", {}).get("loo_all_pass_vs_prior", False),
        )
    )
    deff_pass = bool(
        deff.get("frontier_norm_defensible", False)
        if dpolicy == "frontier"
        else deff.get("defensible_for_public_sota", False)
    )

    if track == "de-only":
        checks = {
            "nominal_de_only_pass": bool(deo.get("is_stronger_than_prior_best", False)),
            "conservative_de_only_pass": bool(adeo.get("conservative", {}).get("passes_vs_prior", False)),
            "calibration_gate_pass": bool(cal.get("all_pass", False)),
            "correlation_scan_pass": bool(cor_low.get("all_pass_vs_prior", False)),
            "loo_de_only_all_pass": de_loo,
            "defensibility_pass": deff_pass,
        }
    elif track == "joint":
        checks = {
            "nominal_joint_cs_pass": bool(cs.get("is_stronger_than_prior_best", False)),
            "nominal_joint_de_pass": bool(dej.get("is_stronger_than_prior_best", False)),
            "conservative_joint_cs_pass": bool(acs.get("conservative", {}).get("passes_vs_prior", False)),
            "conservative_joint_de_pass": bool(adej.get("conservative", {}).get("passes_vs_prior", False)),
            "calibration_gate_pass": bool(cal.get("all_pass", False)),
            "correlation_scan_pass": bool(cor_low.get("all_pass_vs_prior", False)),
            "loo_joint_all_pass": joint_loo,
            "defensibility_pass": deff_pass,
        }
    else:
        checks = {
            "nominal_joint_cs_pass": bool(cs.get("is_stronger_than_prior_best", False)),
            "nominal_joint_de_pass": bool(dej.get("is_stronger_than_prior_best", False)),
            "nominal_de_only_pass": bool(deo.get("is_stronger_than_prior_best", False)),
            "conservative_joint_cs_pass": bool(acs.get("conservative", {}).get("passes_vs_prior", False)),
            "conservative_joint_de_pass": bool(adej.get("conservative", {}).get("passes_vs_prior", False)),
            "conservative_de_only_pass": bool(adeo.get("conservative", {}).get("passes_vs_prior", False)),
            "calibration_gate_pass": bool(cal.get("all_pass", False)),
            "correlation_scan_pass": bool(cor_low.get("all_pass_vs_prior", False)),
            "loo_joint_all_pass": joint_loo,
            "loo_de_only_all_pass": de_loo,
            "defensibility_pass": deff_pass,
        }

    if indep is None:
        checks["independent_gls_audit_present"] = False
        checks["independent_gls_audit_pass"] = False
    else:
        checks["independent_gls_audit_present"] = True
        checks["independent_gls_audit_pass"] = bool(indep.get("all_pass", False))

    if dpolicy == "frontier":
        if feas is None:
            checks["feasibility_certificate_present"] = False
            checks["frontier_thresholds_feasible"] = False
        else:
            checks["feasibility_certificate_present"] = True
            checks["frontier_thresholds_feasible"] = bool(feas.get("frontier_thresholds_feasible", False))

    hard_pass = all(checks.values())

    payload = {
        "hard_claim_pass": bool(hard_pass),
        "checks": checks,
        "failure_reasons": [k for k, v in checks.items() if not v],
        "policy": {
            "claim_track": track,
            "defensibility_policy": dpolicy,
            "requires_nominal_and_conservative_pass": True,
            "requires_calibration_gate_pass": True,
            "requires_correlation_scan_pass": True,
            "requires_leave_one_out_all_pass": True,
            "requires_defensibility_pass": True,
            "requires_independent_gls_audit_pass": True,
            "requires_feasibility_certificate_for_frontier_policy": bool(dpolicy == "frontier"),
            "correlation_policy": "uses low_correlation_regime in correlation_summary.json (predefined plausible |rho| domain)",
            "note": "This is intentionally strict; fail => do not make 'unattackable SOTA' public claim.",
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
