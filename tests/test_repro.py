"""The ARS reproducibility thresholds: exact / 5 % / 10 %, zero handling, timing excluded."""

import tempfile
import unittest
from pathlib import Path

from bridge_grpo.repro import (
    CANNOT_VERIFY,
    FILE_EXTRA,
    FILE_MISSING,
    MATCH,
    MISMATCH,
    NOT_REPRODUCIBLE,
    PARTIALLY_REPRODUCIBLE,
    REPRODUCIBLE,
    SKIPPED_TIMING,
    WITHIN_TOLERANCE,
    Determinism,
    compare_metrics,
    compare_output_files,
    verdict,
)

SCRATCH = Path(__file__).resolve().parents[1] / ".scratch"


class MetricTest(unittest.TestCase):
    def test_deterministic_needs_exact_match(self):
        rows = compare_metrics({"J": 1.0, "eta": 0.5}, {"J": 1.0, "eta": 0.5 + 1e-9}, Determinism.DETERMINISTIC)
        self.assertEqual({row.name: row.status for row in rows}, {"J": MATCH, "eta": MISMATCH})
        self.assertEqual(verdict(rows), NOT_REPRODUCIBLE)

    def test_stochastic_five_percent(self):
        within = compare_metrics({"J": 2.0}, {"J": 2.09}, Determinism.STOCHASTIC)[0]  # 4.3 %
        beyond = compare_metrics({"J": 2.0}, {"J": 2.11}, Determinism.STOCHASTIC)[0]  # 5.2 %
        self.assertEqual((within.status, beyond.status), (WITHIN_TOLERANCE, MISMATCH))

    def test_environment_sensitive_ten_percent(self):
        env = Determinism.ENVIRONMENT_SENSITIVE
        within = compare_metrics({"J": 2.0}, {"J": 2.19}, env)[0]  # 8.7 %
        beyond = compare_metrics({"J": 2.0}, {"J": 2.23}, env)[0]  # 10.3 %
        self.assertEqual((within.status, beyond.status), (WITHIN_TOLERANCE, MISMATCH))

    def test_zero_baseline_and_timing(self):
        rows = compare_metrics({"J": 0.0, "train_seconds": 3.0}, {"J": 0.0, "train_seconds": 9.0}, Determinism.STOCHASTIC)
        self.assertEqual({row.name: row.status for row in rows}, {"J": MATCH, "train_seconds": SKIPPED_TIMING})
        self.assertEqual(verdict(rows), REPRODUCIBLE)

    def test_nested_missing_and_primary(self):
        rows = compare_metrics(
            {"final": {"J": 1.0, "eta": 0.5}}, {"final": {"J": 1.5, "eta": 0.5, "extra": 1.0}}, Determinism.STOCHASTIC
        )
        self.assertEqual(
            {row.name: row.status for row in rows},
            {"final.J": MISMATCH, "final.eta": MATCH, "final.extra": "MISSING"},
        )
        self.assertEqual(verdict(rows, primary=["eta"]), PARTIALLY_REPRODUCIBLE)
        self.assertEqual(verdict(rows), NOT_REPRODUCIBLE)
        self.assertEqual(verdict([]), CANNOT_VERIFY)


class FileTest(unittest.TestCase):
    def test_files_by_presence_and_size(self):
        SCRATCH.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            original, rerun = Path(tmp) / "original", Path(tmp) / "rerun"
            for directory in (original, rerun):
                directory.mkdir()
                (directory / "metrics.json").write_bytes(b"{}")
            (original / "trace.json").write_bytes(b"12345")
            (rerun / "extra.txt").write_bytes(b"x")
            metric_rows = compare_metrics({"J": 1.0}, {"J": 1.0}, Determinism.STOCHASTIC)
            file_rows = compare_output_files(original, rerun, Determinism.STOCHASTIC)
            self.assertEqual(
                {row.name: row.status for row in file_rows},
                {"metrics.json": MATCH, "trace.json": FILE_MISSING, "extra.txt": FILE_EXTRA},
            )
            self.assertEqual(verdict(metric_rows), REPRODUCIBLE)
            self.assertEqual(verdict(metric_rows, file_rows), PARTIALLY_REPRODUCIBLE)


if __name__ == "__main__":
    unittest.main()
