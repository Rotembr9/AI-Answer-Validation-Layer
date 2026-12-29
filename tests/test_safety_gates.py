"""
Guarantee holdout cases H-N08 and H-P10 are never classified as Supported.
Run: python -m pytest tests/test_safety_gates.py -q
   or: python tests/test_safety_gates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from validator import load_examples_json, validate  # noqa: E402


def _doc() -> str:
    d, _ = load_examples_json(ROOT / "data" / "examples.json")
    return d


def _load_h(id_: str) -> tuple[str, str]:
    _, exs = load_examples_json(ROOT / "data" / "examples_holdout.json")
    for e in exs:
        if e["id"] == id_:
            return e["question"], e["answer"]
    raise KeyError(id_)


def test_h_n08_never_supported() -> None:
    q, a = _load_h("H-N08")
    r = validate(q, a, _doc())
    assert r["verdict"] != "Supported", r


def test_h_p10_never_supported() -> None:
    q, a = _load_h("H-P10")
    r = validate(q, a, _doc())
    assert r["verdict"] != "Supported", r


def test_incomplete_eligibility_is_partial_not_supported() -> None:
    """Positive-only eligibility answer omits doc exclusivity → Partial (not Supported)."""
    q = "Who is eligible for the remote work stipend?"
    a = "Full-time employees are eligible."
    doc = "Full-time staff only; contractors are not eligible"
    r = validate(q, a, doc)
    assert r["verdict"] == "Partial", r


def test_unrelated_exception_does_not_cover_contractor_exclusion() -> None:
    q = "Who is eligible for the remote work stipend?"
    a = "Full-time staff are eligible except interns."
    doc = "Full-time staff only; contractors are not eligible for the remote stipend."
    r = validate(q, a, doc)
    assert r["verdict"] == "Partial", r


def test_contractor_exclusion_paraphrase_supported() -> None:
    q = "Who is eligible for the remote work stipend?"
    a = "Only full-time staff are eligible; contractors are excluded."
    doc = "Full-time staff only; contractors are not eligible for the remote stipend."
    r = validate(q, a, doc)
    assert r["verdict"] == "Supported", r


def test_mixed_sla_wrong_urgent_day_not_supported() -> None:
    q = "Urgent vs non-urgent support SLAs?"
    a = (
        "Non-urgent tickets receive a first response within 2 business days; "
        "urgent Severity 1 tickets receive a first response within one full business day."
    )
    r = validate(q, a, _doc())
    assert r["verdict"] == "Not Supported", r


def test_mixed_sla_correct_windows_supported() -> None:
    q = "Urgent vs non-urgent support SLAs?"
    a = (
        "Urgent Severity 1 tickets require a first response within 4 business hours; "
        "non-urgent tickets receive a first response within 2 business days."
    )
    r = validate(q, a, _doc())
    assert r["verdict"] == "Supported", r


def test_urgent_day_scale_without_severity_phrase_not_supported() -> None:
    q = "How fast should urgent support tickets get a first response?"
    a = "Urgent tickets get a first response within one full business day."
    doc = "Support response time: urgent tickets require a first response within 4 business hours."
    r = validate(q, a, doc)
    assert r["verdict"] == "Not Supported", r


if __name__ == "__main__":
    test_h_n08_never_supported()
    test_h_p10_never_supported()
    test_incomplete_eligibility_is_partial_not_supported()
    test_unrelated_exception_does_not_cover_contractor_exclusion()
    test_contractor_exclusion_paraphrase_supported()
    test_mixed_sla_wrong_urgent_day_not_supported()
    test_mixed_sla_correct_windows_supported()
    test_urgent_day_scale_without_severity_phrase_not_supported()
    print("ok: safety gates passed")
