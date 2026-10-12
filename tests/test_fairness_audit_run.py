"""Unit tests: fairness audit orchestration (audit_feature, plots, run)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from src import fairness_audit as fa
from src.config import GENDER_MAP
from src.fairness_audit import (
    audit_feature,
    plot_fairness_heatmap,
    run_fairness_audit,
)
from src.schema import TARGET_COLUMN

from tests.test_fairness import _make_report_frame


class TestAuditFeature:
    def test_rows_per_group_with_real_model(
        self, synthetic_frame, preprocessed_bundle, tiny_lr
    ) -> None:
        X_scaled = preprocessed_bundle["X_train"].iloc[:400]
        # raw frame must carry the same (post-split) index as the scaled one
        X_raw = synthetic_frame.drop(columns=[TARGET_COLUMN]).loc[X_scaled.index]
        y = preprocessed_bundle["y_train"].loc[X_scaled.index]

        report = audit_feature(
            tiny_lr,
            "logistic_regression",
            X_raw,
            y,
            X_scaled,
            "x2",
            GENDER_MAP,
        )
        assert set(report["Group"]) == {"Male", "Female"}
        assert (report["Count"] > 0).all()
        assert report["Selection Rate"].between(0, 1).all()

    def test_small_groups_dropped(
        self, synthetic_frame, preprocessed_bundle, tiny_lr
    ) -> None:
        X_scaled = preprocessed_bundle["X_train"].iloc[:10]
        X_raw = synthetic_frame.drop(columns=[TARGET_COLUMN]).loc[X_scaled.index].copy()
        y = preprocessed_bundle["y_train"].loc[X_scaled.index]
        X_raw["x2"] = 1  # single group -> audit yields one row
        report = audit_feature(tiny_lr, "lr", X_raw, y, X_scaled, "x2", GENDER_MAP)
        assert len(report) == 1  # only Male group survives


class TestPlots:
    def test_heatmap_written_per_feature(self, tmp_path) -> None:
        df = _make_report_frame({("lr", "Male"): 0.5, ("lr", "Female"): 0.4})
        df["Feature"] = "x2"
        plot_fairness_heatmap(df, tmp_path)
        assert (tmp_path / "fairness_recall_x2.png").exists()


class TestRunFairnessAudit:
    def test_end_to_end_with_stubbed_io(
        self,
        monkeypatch,
        tmp_path,
        synthetic_frame,
        preprocessed_bundle,
        tiny_lr,
    ) -> None:
        X_scaled = preprocessed_bundle["X_train"].iloc[:100]
        # full raw frame (indices are a superset) — align_indices trims it
        X_raw = synthetic_frame.drop(columns=[TARGET_COLUMN])
        y_raw = pd.Series(synthetic_frame[TARGET_COLUMN].values, index=X_raw.index)

        monkeypatch.setattr(
            fa, "load_raw_test_split", lambda: (X_raw.copy(), y_raw.copy())
        )
        monkeypatch.setattr(
            fa, "load_preprocessed", lambda: {"X_test": X_scaled.copy()}
        )
        monkeypatch.setattr(
            fa, "joblib", type("J", (), {"load": staticmethod(lambda p: tiny_lr)})
        )
        monkeypatch.setattr(fa, "MODEL_NAMES", ("logistic_regression",))
        monkeypatch.setattr(fa, "RESULTS_DIR", tmp_path)
        monkeypatch.setattr(fa, "FAIRNESS_DIR", tmp_path / "plots")

        report = run_fairness_audit()
        assert (tmp_path / "fairness_report.csv").exists()
        assert (tmp_path / "disparate_impact.csv").exists()
        assert set(report["Feature"]) == {"x2", "x3"}
        assert np.isfinite(report["Selection Rate"]).all()

        dir_df = pd.read_csv(tmp_path / "disparate_impact.csv")
        assert set(dir_df.columns) == {
            "Model",
            "Feature",
            "Privileged",
            "Unprivileged",
            "DIR",
            "Flag",
        }
