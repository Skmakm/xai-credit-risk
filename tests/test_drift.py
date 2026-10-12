"""Unit tests: Evidently drift report wrapper (src/drift_report.py)."""

from __future__ import annotations

from pathlib import Path

from src.drift_report import generate_drift_report
from src.schema import TARGET_COLUMN

from tests.conftest import make_synthetic_frame


class TestGenerateDriftReport:
    def test_report_written_for_shifted_windows(self, tmp_path: Path) -> None:
        ref = make_synthetic_frame(400, seed=1).drop(columns=[TARGET_COLUMN])
        cur = make_synthetic_frame(400, seed=2).drop(columns=[TARGET_COLUMN])
        out = generate_drift_report(ref, cur, out_path=tmp_path / "drift.html")

        assert out.exists()
        assert out.stat().st_size > 10_000  # non-trivial HTML document
        assert "drift" in out.read_text(errors="ignore").lower()

    def test_identical_windows_report_no_drift(self) -> None:
        # directly exercise the Evidently verdict (spec scenario)
        try:
            from evidently.legacy.metric_preset import DataDriftPreset
            from evidently.legacy.report import Report
        except ImportError:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

        ref = make_synthetic_frame(300, seed=3).drop(columns=[TARGET_COLUMN])
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=ref.copy())
        result = report.as_dict()
        assert result["metrics"][0]["result"]["dataset_drift"] is False
