"""Unit tests: training orchestration + MLflow logging/promotion."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from src import quick_train as qt
from src.config import MODEL_NAMES
from src.mlflow_utils import log_model_run, promote_run


@pytest.fixture()
def isolated_training(monkeypatch, tmp_path, preprocessed_bundle):
    """Redirect quick_train I/O to a temp sandbox with synthetic data."""
    data_path = tmp_path / "preprocessed_data.pkl"
    joblib.dump(preprocessed_bundle, data_path)

    monkeypatch.setattr(qt, "DATA_DIR", tmp_path)
    monkeypatch.setattr(qt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(qt, "RESULTS_DIR", tmp_path / "results")
    (tmp_path / "models").mkdir()
    (tmp_path / "results").mkdir()
    return tmp_path


class TestQuickTrain:
    def test_trains_subset_and_persists_artefacts(self, isolated_training) -> None:
        models, legacy, X_test, y_test = qt.quick_train_models(
            model_names=("logistic_regression", "lightgbm")
        )
        assert set(models) == {"logistic_regression", "lightgbm"}
        assert len(X_test) == len(y_test) == 100
        for name in models:
            assert (isolated_training / "models" / f"{name}.pkl").exists()
            assert 0 <= legacy[name]["f1"] <= 1
        assert (isolated_training / "results" / "results.csv").exists()
        assert (isolated_training / "results" / "quick_results.pkl").exists()

    def test_results_table_shape(self, isolated_training) -> None:
        qt.quick_train_models(model_names=("logistic_regression",))
        df = pd.read_csv(isolated_training / "results" / "results.csv")
        assert list(df.columns)[1:] == [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
        ]

    def test_default_model_names_is_full_roster(self) -> None:
        # default call must keep training all three (torch required, so we
        # only assert the constant wiring, not run it)
        assert MODEL_NAMES == (
            "logistic_regression",
            "lightgbm",
            "tabnet",
        )


class TestMlflowLogging:
    def test_run_logged_with_params_metrics_artifact(
        self, tmp_path, preprocessed_bundle, tiny_lr
    ) -> None:
        from mlflow.tracking import MlflowClient

        model_path = tmp_path / "lightgbm.pkl"
        joblib.dump(tiny_lr, model_path)

        metrics = {"Accuracy": 0.7, "F1-Score": 0.55, "ROC-AUC": 0.75}
        run_id = log_model_run(
            "logistic_regression",
            metrics=metrics,
            artifact_path=model_path,
            dataset_size=500,
            tracking_uri=tmp_path / "mlruns",
        )

        client = MlflowClient(tracking_uri=str(tmp_path / "mlruns"))
        run = client.get_run(run_id)
        assert run.data.metrics["f1_score"] == pytest.approx(0.55)
        assert run.data.metrics["roc_auc"] == pytest.approx(0.75)
        assert run.data.tags["dataset_size"] == "500"
        assert run.data.tags["seed"] == "42"
        assert "max_iter" in run.data.params
        assert any(
            a.path.endswith(".pkl") for a in client.list_artifacts(run_id, "models")
        )

    def test_two_runs_are_comparable(
        self, tmp_path, preprocessed_bundle, tiny_lr
    ) -> None:
        model_path = tmp_path / "model.pkl"
        joblib.dump(tiny_lr, model_path)
        id1 = log_model_run(
            "lightgbm", {"F1-Score": 0.5}, model_path, tracking_uri=tmp_path / "mlruns"
        )
        id2 = log_model_run(
            "lightgbm", {"F1-Score": 0.6}, model_path, tracking_uri=tmp_path / "mlruns"
        )
        assert id1 != id2


class TestPromotionGate:
    def _make_run(self, store: Path, f1: float) -> str:
        model_path = store / "model.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"stub": True}, model_path)
        return log_model_run(
            "lightgbm",
            metrics={"F1-Score": f1},
            artifact_path=model_path,
            tracking_uri=store / "mlruns",
        )

    def test_qualifying_run_promoted(self, tmp_path) -> None:
        store = tmp_path / "qualifies"
        run_id = self._make_run(store, f1=0.55)

        prod = tmp_path / "production"
        dest = promote_run(
            run_id,
            tracking_uri=store / "mlruns",
            production_dir=prod,
            threshold=0.50,
        )
        assert dest.exists()
        meta = json.loads((prod / "promotion_metadata.json").read_text())
        assert meta["run_id"] == run_id
        assert meta["f1_score"] == pytest.approx(0.55)
        assert meta["threshold"] == 0.50

    def test_below_threshold_run_refused(self, tmp_path) -> None:
        store = tmp_path / "fails"
        run_id = self._make_run(store, f1=0.35)

        prod = tmp_path / "production"
        with pytest.raises(SystemExit) as excinfo:
            promote_run(
                run_id,
                tracking_uri=store / "mlruns",
                production_dir=prod,
                threshold=0.50,
            )
        assert excinfo.value.code == 1
        assert not prod.exists() or not any(prod.iterdir())

    def test_missing_f1_refused(self, tmp_path) -> None:
        store = tmp_path / "nof1"
        store.mkdir()
        model_path = store / "model.pkl"
        joblib.dump({}, model_path)
        run_id = log_model_run(
            "lightgbm",
            metrics={"Accuracy": 0.9},  # no F1 logged
            artifact_path=model_path,
            tracking_uri=store / "mlruns",
        )
        with pytest.raises(SystemExit):
            promote_run(
                run_id,
                tracking_uri=store / "mlruns",
                production_dir=tmp_path / "prod",
            )
