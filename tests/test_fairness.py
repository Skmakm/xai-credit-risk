"""Unit tests: fairness audit primitives (DIR computation, 80% rule)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.fairness_audit import _subgroup_metrics, compute_disparate_impact


def _make_report_frame(rates: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Build a fairness-report-shaped frame from selection rates."""
    rows = []
    for (model, group), rate in rates.items():
        rows.append(
            {
                "Model": model,
                "Feature": "x2",
                "Group": group,
                "Count": 100,
                "Accuracy": 0.7,
                "Precision": 0.5,
                "Recall": 0.6,
                "F1-Score": 0.55,
                "ROC-AUC": 0.75,
                "Selection Rate": rate,
            }
        )
    return pd.DataFrame(rows)


class TestDisparateImpact:
    def test_dir_is_ratio_of_selection_rates(self) -> None:
        df = _make_report_frame({("lr", "Male"): 0.50, ("lr", "Female"): 0.35})
        dir_df = compute_disparate_impact(df)
        row = dir_df[(dir_df["Unprivileged"] == "Female")].iloc[0]
        assert row["DIR"] == pytest.approx(0.35 / 0.50, abs=1e-4)
        assert row["Privileged"] == "Male"

    def test_privileged_group_is_highest_rate(self) -> None:
        df = _make_report_frame(
            {("lgbm", "A"): 0.20, ("lgbm", "B"): 0.50, ("lgbm", "C"): 0.30}
        )
        dir_df = compute_disparate_impact(df)
        unpriv = set(dir_df["Unprivileged"])
        assert unpriv == {"A", "C"}
        assert (dir_df["Privileged"] == "B").all()

    def test_eighty_percent_rule_fail(self) -> None:
        # 0.30 / 0.50 = 0.60 < 0.80 -> FAIL
        df = _make_report_frame({("lr", "A"): 0.50, ("lr", "B"): 0.30})
        dir_df = compute_disparate_impact(df)
        failing = dir_df[dir_df["Unprivileged"] == "B"].iloc[0]
        assert failing["DIR"] < 0.80
        assert failing["Flag"] == "FAIL"

    def test_eighty_percent_rule_pass(self) -> None:
        # 0.45 / 0.50 = 0.90 >= 0.80 -> PASS
        df = _make_report_frame({("lgbm", "A"): 0.50, ("lgbm", "B"): 0.45})
        dir_df = compute_disparate_impact(df)
        passing = dir_df[dir_df["Unprivileged"] == "B"].iloc[0]
        assert passing["DIR"] >= 0.80
        assert passing["Flag"] == "PASS"

    def test_single_group_produces_no_rows(self) -> None:
        df = _make_report_frame({("lr", "OnlyGroup"): 0.5})
        assert compute_disparate_impact(df).empty


class TestSubgroupMetrics:
    def test_metrics_computed_on_known_vector(self) -> None:
        y_true = pd.Series([1, 0, 1, 0, 1, 1, 0, 1])
        y_pred = np.array([1, 0, 0, 0, 1, 1, 0, 1])
        y_proba = np.array([0.9, 0.2, 0.4, 0.3, 0.8, 0.7, 0.1, 0.85])
        m = _subgroup_metrics(y_true, y_pred, y_proba)
        assert m is not None
        assert m["Selection Rate"] == pytest.approx(y_pred.mean())
        assert m["Accuracy"] == pytest.approx(np.mean(y_pred == y_true))
        assert 0 <= m["ROC-AUC"] <= 1

    def test_too_few_rows_returns_none(self) -> None:
        y_true = pd.Series([1, 0])
        m = _subgroup_metrics(y_true, np.array([1, 0]), np.array([0.9, 0.1]))
        assert m is None

    def test_single_class_auc_is_nan(self) -> None:
        y_true = pd.Series([0] * 10)
        m = _subgroup_metrics(
            y_true, np.zeros(10, dtype=int), np.linspace(0.1, 0.9, 10)
        )
        assert m is not None
        assert np.isnan(m["ROC-AUC"])
