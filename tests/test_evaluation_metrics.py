"""Regression tests for evaluation/report metric accounting."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_supported_precision_counts_predicted_supported_false_positives() -> None:
    data = {
        "source_document": "Remote work is allowed for full-time staff.",
        "examples": [
            {
                "id": "S",
                "question": "Is remote work allowed?",
                "answer": "Remote work is allowed for full-time staff.",
                "expected_label": "Supported",
            },
            {
                "id": "FP",
                "question": "Is remote work allowed?",
                "answer": "Remote work is allowed for full-time staff.",
                "expected_label": "Not Supported",
            },
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "metrics.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "tests" / "evaluate_examples.py"), str(path)],
            cwd=ROOT,
            text=True,
        )
    assert "Supported precision: 0.5000" in out, out
    assert "Non-Supported truth -> Supported (strict, should be 0): 1" in out, out


if __name__ == "__main__":
    test_supported_precision_counts_predicted_supported_false_positives()
    print("ok: Supported precision counts predicted-Supported false positives")
