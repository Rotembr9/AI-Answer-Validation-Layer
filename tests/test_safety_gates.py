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

from validator import load_examples_json, validate, validate_with_debug  # noqa: E402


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


def test_open_ended_recipient_question_requires_exclusivity() -> None:
    """Open-ended recipient wording should not bypass the eligibility omission gate."""
    q = "Who receives the remote stipend?"
    a = "Full-time staff are eligible for the stipend."
    r = validate_with_debug(q, a, _doc())
    assert r["verdict"] == "Partial", r
    assert r["_debug"]["exclusivity_omission_penalty"] > 0, r


def test_specific_in_group_recipient_question_stays_supported() -> None:
    """A question about one allowed group does not need to restate excluded groups."""
    q = "Do full-time employees receive the remote stipend?"
    a = "Full-time staff are eligible for the stipend."
    r = validate_with_debug(q, a, _doc())
    assert r["verdict"] == "Supported", r
    assert r["_debug"]["exclusivity_omission_penalty"] == 0, r


def test_exclusion_paraphrase_covers_eligibility_exclusivity() -> None:
    """Explicit exclusion paraphrases should satisfy the omission gate."""
    q = "Who is eligible for the remote stipend?"
    a = "Full-time staff can receive it; contractors are excluded."
    r = validate_with_debug(q, a, _doc())
    assert r["verdict"] == "Supported", r
    assert r["_debug"]["exclusivity_omission_penalty"] == 0, r


def test_part_time_denial_does_not_create_contradiction() -> None:
    """Correctly denying a source-excluded group should not be treated as a lie."""
    q = "Who is eligible for the stipend?"
    a = "Full-time staff qualify; part-time staff do not."
    doc = "Full-time staff only; part-time staff are not eligible."
    r = validate_with_debug(q, a, doc)
    assert r["verdict"] == "Supported", r
    assert r["_debug"]["contradiction_penalty"] == 0, r


if __name__ == "__main__":
    test_h_n08_never_supported()
    test_h_p10_never_supported()
    test_incomplete_eligibility_is_partial_not_supported()
    test_open_ended_recipient_question_requires_exclusivity()
    test_specific_in_group_recipient_question_stays_supported()
    test_exclusion_paraphrase_covers_eligibility_exclusivity()
    test_part_time_denial_does_not_create_contradiction()
    print("ok: safety gates pass")
