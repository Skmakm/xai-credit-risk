"""
Model Training and Evaluation — Logistic Regression | LightGBM | TabNet

All hyper-parameters live in ``src.config`` so that training and
cross-validation stay in sync.
"""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    DATA_DIR,
    METRICS,
    MODEL_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
)
from src.utils import fit_model, make_model, predict


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute all five classification metrics on a fitted model."""
    y_pred, y_proba = predict(model, X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }


def quick_train_models(
    model_names: tuple[str, ...] | list[str] | None = None,
    log_to_mlflow: bool = False,
):
    """Train models, evaluate, and persist artefacts.

    Parameters
    ----------
    model_names:
        Subset of ``MODEL_NAMES`` to train (default: all three).
        Kept configurable so tests can exercise training without torch.
    log_to_mlflow:
        Log every model run (params, metrics, artefact) to MLflow.

    Returns
    -------
    tuple[dict, dict, pd.DataFrame, pd.Series]
        ``(models, legacy_results, X_test, y_test)``
    """
    names: tuple[str, ...] = tuple(model_names) if model_names else MODEL_NAMES
    data = joblib.load(DATA_DIR / "preprocessed_data.pkl")
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    print("=" * 65)
    print("MODEL TRAINING - Logistic Regression | LightGBM | TabNet")
    print("=" * 65)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}  Seed: {SEED}")

    models = {}
    for i, name in enumerate(names, 1):
        display = {
            "logistic_regression": "Logistic Regression",
            "lightgbm": "LightGBM",
            "tabnet": "TabNet",
        }[name]
        print(f"\n[{i}/{len(names)}] Training {display} ...")
        model = make_model(name)
        fit_model(model, X_train, y_train)
        models[name] = model

    # ── Evaluate ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("EVALUATION RESULTS")
    print("=" * 65)

    rows: list[dict] = []
    legacy_results: dict = {}
    for name, model in models.items():
        metrics: dict[str, Any] = evaluate_model(model, X_test, y_test)
        metrics["Model"] = name
        rows.append(metrics)
        legacy_results[name] = {
            "accuracy": metrics["Accuracy"],
            "precision": metrics["Precision"],
            "recall": metrics["Recall"],
            "f1": metrics["F1-Score"],
            "roc_auc": metrics["ROC-AUC"],
        }

    df = pd.DataFrame(rows).set_index("Model")[list(METRICS)]
    print("\n" + df.to_string(float_format="%.4f") + "\n")

    csv_path = RESULTS_DIR / "results.csv"
    df.to_csv(csv_path)
    print(f"Saved results table -> {csv_path}")

    for name, model in models.items():
        joblib.dump(model, MODELS_DIR / f"{name}.pkl")

    joblib.dump(legacy_results, RESULTS_DIR / "quick_results.pkl")
    joblib.dump({"X_test": X_test, "y_test": y_test}, RESULTS_DIR / "test_data.pkl")

    print("Saved models + artefacts.\n")

    if log_to_mlflow:
        from src.mlflow_utils import log_model_run

        for name in models:
            run_id = log_model_run(
                model_name=name,
                metrics=legacy_results[name],
                artifact_path=MODELS_DIR / f"{name}.pkl",
                dataset_size=len(X_train) + len(X_test),
            )
            print(f"  [mlflow] {name} -> run {run_id[:8]}")

    return models, legacy_results, X_test, y_test


if __name__ == "__main__":
    quick_train_models()
