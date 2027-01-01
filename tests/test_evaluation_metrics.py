"""Regression coverage for report metrics used in safety summaries."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.generate_report import _run_dataset


def test_supported_precision_counts_predicted_supported_false_positives() -> None:
    result = _run_dataset("data/examples_holdout.json")
    assert result.any_false_supported == 0
    assert result.supported_precision == 1.0


if __name__ == "__main__":
    test_supported_precision_counts_predicted_supported_false_positives()
    print("ok: supported precision counts predicted Supported labels")
