"""
Pipeline orchestrator — single entry point for the entire XAI framework.

Run::

    python main.py

This executes all stages from data loading through fairness analysis.
"""

from __future__ import annotations

import joblib
from src.analysis import main as analysis_main
from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.cross_validation import main as cv_main
from src.data_loader import CreditRiskDataLoader
from src.fairness_audit import main as fairness_main
from src.generate_images import main as images_main
from src.lime_explainer import main as lime_main
from src.model_comparison import main as comparison_main
from src.preprocessor import CreditRiskPreprocessor
from src.quick_train import quick_train_models
from src.shap_explainer import main as shap_main
from src.shap_fairness import main as shap_fairness_main

for d in [DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(exist_ok=True)


def main() -> None:
    print("=" * 80)
    print("EXPLAINABLE AI (XAI) FOR CREDIT RISK PREDICTION")
    print("COMPLETE PIPELINE EXECUTION")
    print("=" * 80)

    # ── Step 1: Data ──────────────────────────────────────────────
    print("\nSTEP 1: DATA LOADING AND EXPLORATION")
    print("-" * 50)
    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()
    loader.explore_data(save_plots=True)

    # ── Step 2: Preprocessing ─────────────────────────────────────
    print("\nSTEP 2: DATA PREPROCESSING")
    print("-" * 50)
    preprocessor = CreditRiskPreprocessor(scaler_type="standard")
    preprocessor.target_column = "default"
    preprocessor.feature_columns = [c for c in data.columns if c != "default"]

    X_train, X_test, y_train, y_test = preprocessor.split_data_transformed(
        data,
        test_size=0.2,
        random_state=42,
    )
    preprocessed_data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": X_train.columns.tolist(),
    }
    joblib.dump(preprocessed_data, DATA_DIR / "preprocessed_data.pkl")
    joblib.dump(preprocessor, DATA_DIR / "preprocessor.pkl")
    print("Preprocessing completed and saved")

    # ── Step 3: Training ──────────────────────────────────────────
    print("\nSTEP 3: MODEL TRAINING")
    print("-" * 50)
    quick_train_models()

    # ── Step 4: Cross-validation ──────────────────────────────────
    print("\nSTEP 4: STRATIFIED K-FOLD CROSS-VALIDATION")
    print("-" * 50)
    try:
        cv_main()
    except Exception as e:
        print(f"Cross-validation failed: {e}")

    # ── Step 5: Baseline comparison ───────────────────────────────
    print("\nSTEP 5: BASELINE vs. SOTA COMPARISON")
    print("-" * 50)
    try:
        comparison_main()
    except Exception as e:
        print(f"Model comparison failed: {e}")

    # ── Step 6: SHAP ──────────────────────────────────────────────
    print("\nSTEP 6: SHAP EXPLANATIONS")
    print("-" * 50)
    try:
        shap_main()
    except Exception as e:
        print(f"SHAP explanations failed: {e}")

    # ── Step 7: LIME ──────────────────────────────────────────────
    print("\nSTEP 7: LIME EXPLANATIONS")
    print("-" * 50)
    try:
        lime_main()
    except Exception as e:
        print(f"LIME explanations failed: {e}")

    # ── Step 8: Analysis ──────────────────────────────────────────
    print("\nSTEP 8: COMPREHENSIVE ANALYSIS")
    print("-" * 50)
    try:
        analysis_main()
    except Exception as e:
        print(f"Analysis failed: {e}")

    # ── Step 9: README images ─────────────────────────────────────
    print("\nSTEP 9: GENERATE README IMAGES")
    print("-" * 50)
    try:
        images_main()
    except Exception as e:
        print(f"Image generation failed: {e}")

    # ── Step 10: Fairness (performance) ───────────────────────────
    print("\nSTEP 10: FAIRNESS AUDIT")
    print("-" * 50)
    try:
        fairness_main()
    except Exception as e:
        print(f"Fairness audit failed: {e}")

    # ── Step 11: Fairness (SHAP) ──────────────────────────────────
    print("\nSTEP 11: SHAP-BASED FAIRNESS ANALYSIS")
    print("-" * 50)
    try:
        shap_fairness_main()
    except Exception as e:
        print(f"SHAP fairness analysis failed: {e}")

    # ── Summary ───────────────────────────────────────────────────
    print("\nSTEP 12: PROJECT SUMMARY")
    print("-" * 50)
    try:
        model_results = joblib.load(RESULTS_DIR / "quick_results.pkl")
        best_acc = max(r["accuracy"] for r in model_results.values())
        best_auc = max(r["roc_auc"] for r in model_results.values())
        print(f"\nBest Accuracy: {best_acc:.3f}")
        print(f"Best ROC-AUC:  {best_auc:.3f}")
        print("\nOUTPUTS:")
        print("  models/          Trained model files")
        print("  results/         Metrics, CV, fairness reports")
        print("  outputs/shap/    SHAP plots (9)")
        print("  outputs/fairness/ Fairness plots (8)")
        print("  outputs/images/  README plots (3)")
        print("  figures/         LIME + analysis plots")
    except Exception as e:
        print(f"Could not generate summary: {e}")

    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
