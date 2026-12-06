"""Regression tests for evaluator/reporting metric calculations.

Run: python tests/test_evaluation_metrics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.evaluate_examples import supported_precision  # noqa: E402
from tests.generate_report import _supported_precision  # noqa: E402


def test_supported_precision_counts_predicted_supported_false_positives() -> None:
    expected = ["Supported", "Partial", "Not Supported", "Supported"]
    predicted = ["Supported", "Supported", "Supported", "Partial"]

    # Precision is about the Supported predictions: 1 true positive / 3 predicted Supported.
    assert supported_precision(expected, predicted) == 1 / 3
    assert _supported_precision(expected, predicted) == 1 / 3


if __name__ == "__main__":
    test_supported_precision_counts_predicted_supported_false_positives()
    print("ok: evaluation metrics")
