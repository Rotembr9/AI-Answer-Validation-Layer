"""Regression checks for safety metrics reported by the evaluation harness."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.generate_report import _run_dataset  # noqa: E402


def test_holdout_supported_precision_counts_predicted_supported_rows() -> None:
    result = _run_dataset("data/examples_holdout.json")

    assert result.any_false_supported == 0
    assert result.supported_precision == 1.0


def test_cli_supported_precision_counts_predicted_supported_rows() -> None:
    run = subprocess.run(
        [sys.executable, "tests/evaluate_examples.py", "data/examples_holdout.json"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Supported precision: 1.0000" in run.stdout
    assert "Any non-Supported label -> Supported (incl. Partial): 0" in run.stdout


if __name__ == "__main__":
    test_holdout_supported_precision_counts_predicted_supported_rows()
    test_cli_supported_precision_counts_predicted_supported_rows()
    print("ok: evaluation metrics")
