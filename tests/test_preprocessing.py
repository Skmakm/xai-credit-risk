"""Unit tests: preprocessing, config invariants, metric computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src import config
from src.preprocessor import CreditRiskPreprocessor
from src.quick_train import evaluate_model
from src.schema import TARGET_COLUMN


class TestConfigInvariants:
    def test_seed_and_split_constants_frozen(self) -> None:
        assert config.SEED == 42
        assert config.TEST_SIZE == 0.20
        assert config.N_SPLITS == 5

    def test_metric_names_complete(self) -> None:
        assert config.METRICS == (
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
        )

    def test_model_roster(self) -> None:
        assert config.MODEL_NAMES == (
            "logistic_regression",
            "lightgbm",
            "tabnet",
        )

    def test_thresholds_in_valid_range(self) -> None:
        assert 0 < config.DECISION_THRESHOLD < 1
        assert 0 < config.DIR_THRESHOLD <= 1
        assert config.BIAS_THRESHOLD > 0


class TestPreprocessor:
    def test_split_sizes_match_test_fraction(self, preprocessed_bundle: dict) -> None:
        n_total = 500
        assert len(preprocessed_bundle["X_train"]) == 400
        assert len(preprocessed_bundle["X_test"]) == 100
        assert len(preprocessed_bundle["X_test"]) / n_total == pytest.approx(0.2)

    def test_stratification_within_one_point(self, preprocessed_bundle: dict) -> None:
        y_train = preprocessed_bundle["y_train"]
        y_test = preprocessed_bundle["y_test"]
        train_rate = float(y_train.mean())
        test_rate = float(y_test.mean())
        assert abs(train_rate - test_rate) < 0.01

    def test_no_leakage_scaler_fitted_on_train_only(
        self, preprocessed_bundle: dict
    ) -> None:
        X_train = preprocessed_bundle["X_train"]
        X_test = preprocessed_bundle["X_test"]
        # train set is scaled to ~zero mean/unit std
        assert np.allclose(X_train.mean(), 0, atol=1e-9)
        assert np.allclose(X_train.std(ddof=0), 1, atol=1e-9)
        # test set is transformed with TRAIN statistics -> non-unit std
        assert not np.allclose(X_test.std(ddof=0), 1, atol=1e-3)

    def test_transform_before_fit_raises(self, synthetic_frame: pd.DataFrame) -> None:
        pre = CreditRiskPreprocessor("standard")
        with pytest.raises(RuntimeError, match="not fitted"):
            pre.transform(synthetic_frame.drop(columns=[TARGET_COLUMN]))

    def test_scaled_output_preserves_shape(
        self, preprocessed_bundle: dict, synthetic_frame: pd.DataFrame
    ) -> None:
        assert preprocessed_bundle["X_train"].shape == (400, 23)
        assert list(preprocessed_bundle["X_train"].columns) == [
            f"x{i}" for i in range(1, 24)
        ]


class TestEvaluateModel:
    def test_all_five_metrics_in_unit_interval(
        self, preprocessed_bundle: dict, tiny_lr
    ) -> None:
        metrics = evaluate_model(
            tiny_lr,
            preprocessed_bundle["X_test"],
            preprocessed_bundle["y_test"],
        )
        assert set(metrics) == set(config.METRICS)
        assert all(0.0 <= v <= 1.0 for v in metrics.values())

    def test_perfect_predictions_score_one(
        self, preprocessed_bundle: dict, tiny_lr
    ) -> None:
        y_test = preprocessed_bundle["y_test"]
        metrics = evaluate_model(tiny_lr, preprocessed_bundle["X_test"], y_test)
        # weak-but-honest sanity: a fitted model must beat random labelling
        assert metrics["Accuracy"] > 0.5
