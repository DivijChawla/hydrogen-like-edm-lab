import json
import subprocess
import sys
from pathlib import Path


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _run_gate(tmp_path: Path, *, defensibility_path: Path) -> dict:
    compare = {"is_stronger_than_prior_best": True}
    audit = {"conservative": {"passes_vs_prior": True}}
    robustness = {"joint": {"loo_all_pass_vs_prior": True}, "de-only": {"loo_all_pass_vs_prior": True}}
    calibration = {"all_pass": True}
    correlation = {"all_pass_vs_prior": True, "low_correlation_regime": {"all_pass_vs_prior": True}}
    independent = {"all_pass": True}

    _write(tmp_path / "compare_cs.json", compare)
    _write(tmp_path / "compare_de.json", compare)
    _write(tmp_path / "compare_de_only.json", compare)
    _write(tmp_path / "audit_cs.json", audit)
    _write(tmp_path / "audit_de.json", audit)
    _write(tmp_path / "audit_de_only.json", audit)
    _write(tmp_path / "robustness.json", robustness)
    _write(tmp_path / "calibration.json", calibration)
    _write(tmp_path / "correlation.json", correlation)
    _write(tmp_path / "independent.json", independent)

    out = tmp_path / "hard.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/prl_hard_claim_gate.py",
            "--compare-cs",
            str(tmp_path / "compare_cs.json"),
            "--compare-de",
            str(tmp_path / "compare_de.json"),
            "--compare-de-only",
            str(tmp_path / "compare_de_only.json"),
            "--audit-cs",
            str(tmp_path / "audit_cs.json"),
            "--audit-de",
            str(tmp_path / "audit_de.json"),
            "--audit-de-only",
            str(tmp_path / "audit_de_only.json"),
            "--robustness",
            str(tmp_path / "robustness.json"),
            "--calibration",
            str(tmp_path / "calibration.json"),
            "--correlation",
            str(tmp_path / "correlation.json"),
            "--defensibility",
            str(defensibility_path),
            "--independent-audit",
            str(tmp_path / "independent.json"),
            "--output",
            str(out),
        ],
        check=True,
    )
    return json.loads(out.read_text(encoding="utf-8"))


def test_hard_gate_requires_defensibility_pass(tmp_path: Path):
    defensibility = tmp_path / "defensibility.json"
    _write(defensibility, {"defensible_for_public_sota": False})
    payload = _run_gate(tmp_path, defensibility_path=defensibility)
    assert payload["hard_claim_pass"] is False
    assert payload["checks"]["defensibility_pass"] is False
    assert "defensibility_pass" in payload["failure_reasons"]


def test_hard_gate_passes_when_all_checks_true(tmp_path: Path):
    defensibility = tmp_path / "defensibility.json"
    _write(defensibility, {"defensible_for_public_sota": True})
    payload = _run_gate(tmp_path, defensibility_path=defensibility)
    assert payload["hard_claim_pass"] is True
    assert payload["checks"]["defensibility_pass"] is True
