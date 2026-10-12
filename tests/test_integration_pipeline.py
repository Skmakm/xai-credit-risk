"""Opt-in integration test — the real end-to-end pipeline.

Excluded from the default run (see pyproject addopts); run explicitly::

    pytest -m integration tests/test_integration_pipeline.py

Requires network (OpenML) and the tabnet extra. Skips automatically when
the integration flag is unset.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pytest
from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR, SEED

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1",
        reason="set RUN_INTEGRATION=1 to run the full pipeline test",
    ),
]


def test_full_pipeline_end_to_end() -> None:
    from src.data_loader import CreditRiskDataLoader
    from src.preprocessor import CreditRiskPreprocessor
    from src.quick_train import quick_train_models

    # Stage 1-2: load + preprocess the real dataset (network required)
    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()
    assert data.shape == (30_000, 24)

    pre = CreditRiskPreprocessor("standard")
    pre.target_column = "default"
    X_train, X_test, y_train, y_test = pre.split_data_transformed(
        data, test_size=0.2, random_state=SEED
    )
    joblib.dump(
        {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test},
        DATA_DIR / "preprocessed_data.pkl",
    )
    joblib.dump(pre, DATA_DIR / "preprocessor.pkl")

    # Stage 3: train all three models (incl. TabNet) + evaluate
    models, legacy_results, _, _ = quick_train_models()

    assert set(models) == {"logistic_regression", "lightgbm", "tabnet"}
    for name in models:
        assert (MODELS_DIR / f"{name}.pkl").exists()
        assert 0.5 < legacy_results[name]["roc_auc"] < 1.0

    # Published regression guard: LightGBM F1 / AUC from the README
    lgbm = legacy_results["lightgbm"]
    assert lgbm["f1"] == pytest.approx(0.533, abs=0.01)
    assert lgbm["roc_auc"] == pytest.approx(0.772, abs=0.01)
    assert (RESULTS_DIR / "results.csv").exists()


def test_drift_report_generated() -> None:
    from src.data_loader import CreditRiskDataLoader
    from src.drift_report import generate_drift_report

    data = CreditRiskDataLoader().load_uci_credit_card()
    features = [c for c in data.columns if c != "default"]
    ref = data[features].iloc[:1_000]
    cur = data[features].iloc[-1_000:]
    out = generate_drift_report(ref, cur, out_path=Path("reports/_it_drift.html"))
    assert out.exists() and out.stat().st_size > 10_000
    out.unlink()
