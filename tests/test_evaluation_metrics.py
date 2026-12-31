"""
Regression checks for evaluation metric semantics.
Run: python tests/test_evaluation_metrics.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from generate_report import _run_dataset  # noqa: E402


def test_holdout_supported_precision_reflects_no_false_supported() -> None:
    result = _run_dataset("data/examples_holdout.json")
    assert result.any_false_supported == 0
    assert result.supported_precision == 1.0


def test_cli_supported_precision_reflects_no_false_supported() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests" / "evaluate_examples.py"),
            str(ROOT / "data" / "examples_holdout.json"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Supported precision: 1.0000" in result.stdout


if __name__ == "__main__":
    test_holdout_supported_precision_reflects_no_false_supported()
    test_cli_supported_precision_reflects_no_false_supported()
    print("ok: evaluation metric semantics passed")
