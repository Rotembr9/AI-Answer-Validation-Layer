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


def test_generic_exception_does_not_cover_contractor_exclusion() -> None:
    q = "Who is eligible for the remote work stipend?"
    a = "Full-time staff are eligible except interns."
    doc = "Full-time staff only; contractors are not eligible"
    r = validate(q, a, doc)
    assert r["verdict"] != "Supported", r


def test_contractor_exception_covers_contractor_exclusion() -> None:
    q = "Who is eligible for the remote work stipend?"
    a = "Full-time staff are eligible except contractors."
    doc = "Full-time staff only; contractors are not eligible"
    r = validate(q, a, doc)
    assert r["verdict"] == "Supported", r


def test_contractor_denial_paraphrase_stays_supported() -> None:
    q = "Who may receive the remote stipend under eligibility rules?"
    a = "Full-time staff may; contractors are explicitly not eligible."
    doc = "Full-time staff only; contractors are not eligible"
    r = validate(q, a, doc)
    assert r["verdict"] == "Supported", r


def test_mixed_sla_wrong_urgent_clause_never_supported() -> None:
    q = "Urgent vs non-urgent support SLAs?"
    a = (
        "Non-urgent tickets receive a first response within 2 business days; "
        "urgent Severity 1 tickets receive a first response within one full business day."
    )
    r = validate(q, a, _doc())
    assert r["verdict"] != "Supported", r


def test_priority_one_day_scale_never_supported() -> None:
    q = "What first-response window applies to urgent tickets?"
    a = "Priority 1 tickets get a first response within one full business day."
    r = validate(q, a, _doc())
    assert r["verdict"] != "Supported", r


def test_closed_nonurgent_cannot_borrow_urgent_sla() -> None:
    q = "What is the first-response time for nonurgent tickets?"
    a = "Nonurgent tickets are answered within 4 business hours."
    r = validate(q, a, _doc())
    assert r["verdict"] != "Supported", r


if __name__ == "__main__":
    test_h_n08_never_supported()
    test_h_p10_never_supported()
    test_incomplete_eligibility_is_partial_not_supported()
    test_generic_exception_does_not_cover_contractor_exclusion()
    test_contractor_exception_covers_contractor_exclusion()
    test_contractor_denial_paraphrase_stays_supported()
    test_mixed_sla_wrong_urgent_clause_never_supported()
    test_priority_one_day_scale_never_supported()
    test_closed_nonurgent_cannot_borrow_urgent_sla()
    print("ok: safety gates passed")
