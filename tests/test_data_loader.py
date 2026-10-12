"""Unit tests: data loader with mocked OpenML fetch (network-free)."""

from __future__ import annotations

import pandas as pd
import pytest
from src import data_loader as dl
from src.data_loader import CreditRiskDataLoader
from src.schema import TARGET_COLUMN


@pytest.fixture()
def mock_openml(monkeypatch, synthetic_frame):
    """Redirect fetch_openml to the synthetic dataset."""

    def fake_fetch_openml(name, version, as_frame, return_X_y):  # noqa: ARG001
        assert as_frame and return_X_y
        X = synthetic_frame.drop(columns=[TARGET_COLUMN])
        y = synthetic_frame[TARGET_COLUMN].astype("category")
        return X, y

    monkeypatch.setattr(dl, "fetch_openml", fake_fetch_openml)


class TestLoadUciCreditCard:
    def test_loads_and_validates(self, mock_openml) -> None:
        loader = CreditRiskDataLoader()
        data = loader.load_uci_credit_card()
        assert data.shape == (500, 24)
        assert loader.target_column == "default"
        assert len(loader.feature_columns) == 23

    def test_corrupt_input_aborts_before_training(
        self, mock_openml, monkeypatch, synthetic_frame
    ) -> None:
        import pandera.pandas as pa

        def bad_fetch(name, version, as_frame, return_X_y):  # noqa: ARG001
            X = synthetic_frame.drop(columns=[TARGET_COLUMN]).copy()
            X.loc[0, "x3"] = 9  # education code out of contract
            return X, synthetic_frame[TARGET_COLUMN].astype("category")

        monkeypatch.setattr(dl, "fetch_openml", bad_fetch)

        loader = CreditRiskDataLoader()
        with pytest.raises(pa.errors.SchemaErrors):
            loader.load_uci_credit_card()


class TestExploration:
    def test_explore_data_summary(self, synthetic_frame) -> None:
        loader = CreditRiskDataLoader()
        loader.data = synthetic_frame
        loader.target_column = TARGET_COLUMN
        loader.feature_columns = [
            c for c in synthetic_frame.columns if c != TARGET_COLUMN
        ]
        summary = loader.explore_data(save_plots=False)
        assert summary["shape"] == (500, 24)
        assert "default" not in summary["numerical"]
        assert len(summary["numerical"]) == 23

    def test_explore_without_data_raises(self) -> None:
        loader = CreditRiskDataLoader()
        with pytest.raises(ValueError, match="No data loaded"):
            loader.explore_data()

    def test_get_data_summary(self, synthetic_frame) -> None:
        loader = CreditRiskDataLoader()
        loader.data = synthetic_frame
        loader.target_column = TARGET_COLUMN
        loader.feature_columns = [
            c for c in synthetic_frame.columns if c != TARGET_COLUMN
        ]
        summary = loader.get_data_summary()
        assert summary["features"] == 23
        assert summary["target"] == "default"

    def test_get_data_summary_empty(self) -> None:
        assert CreditRiskDataLoader().get_data_summary() == {}

    def test_plots_guard_without_data(self) -> None:
        loader = CreditRiskDataLoader()
        with pytest.raises(ValueError, match="No data loaded"):
            loader._generate_exploration_plots([], [])


class TestLoadGermanCredit:
    def test_loads_with_mock(self, monkeypatch, synthetic_frame) -> None:
        y = pd.Series(["1", "2"] * 250, dtype="category")

        def fake_fetch(name, version, as_frame, return_X_y):  # noqa: ARG001
            return (synthetic_frame.drop(columns=[TARGET_COLUMN]), y)

        monkeypatch.setattr(dl, "fetch_openml", fake_fetch)
        loader = CreditRiskDataLoader()
        data = loader.load_german_credit()
        assert loader.target_column == "credit_risk"
        assert set(data["credit_risk"].unique()) <= {0, 1}


class TestPlotGeneration:
    def test_exploration_plots_saved(
        self, monkeypatch, tmp_path, synthetic_frame
    ) -> None:
        monkeypatch.setattr(dl, "FIGURES_DIR", tmp_path)
        loader = CreditRiskDataLoader()
        loader.data = synthetic_frame
        loader.target_column = TARGET_COLUMN
        loader.feature_columns = [
            c for c in synthetic_frame.columns if c != TARGET_COLUMN
        ]
        loader.explore_data(save_plots=True)
        assert (tmp_path / "data_exploration.png").exists()


class TestRawSplitHelpers:
    def test_load_raw_test_split_mocked(self, monkeypatch, synthetic_frame) -> None:
        import src.data_loader as data_loader_mod
        import src.utils as u

        class StubLoader:
            def load_uci_credit_card(self):
                return synthetic_frame.copy()

        monkeypatch.setattr(data_loader_mod, "CreditRiskDataLoader", StubLoader)
        X_test, y_test = u.load_raw_test_split()
        assert len(X_test) == 100
        assert list(X_test.columns) == [
            c for c in synthetic_frame.columns if c != TARGET_COLUMN
        ]

    def test_load_pretrained_bundle(
        self, monkeypatch, tmp_path, preprocessed_bundle
    ) -> None:
        import src.utils as u

        monkeypatch.setattr(u, "DATA_DIR", tmp_path)
        monkeypatch.setattr(u.joblib, "load", lambda p: preprocessed_bundle)
        assert u.load_preprocessed()["X_train"].shape == (400, 23)
