"""
SHAP Explainability Module — research-quality outputs

Generates summary (beeswarm), bar, and force plots for each model
using the appropriate SHAP backend.  All artefacts go to
``outputs/shap/`` at 300 DPI.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.config import (
    MODEL_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    SHAP_DIR,
    SHAP_GLOBAL_SAMPLES,
)
from src.utils import (
    compute_shap_values,
    create_explainer,
    load_preprocessed,
)


def explain_model(
    model,
    X_train,
    X_test,
    model_name: str = "model",
    sample_index: int = 0,
) -> dict:
    """Generate all SHAP artefacts for a single trained model.

    Parameters
    ----------
    model        : fitted classifier with ``.predict`` / ``.predict_proba``
    X_train      : pd.DataFrame — training features (background data)
    X_test       : pd.DataFrame — test features (to explain)
    model_name   : slug used in output filenames
    sample_index : row index in X_test used for the local force plot

    Returns
    -------
    dict  ``{shap_values, feature_names, X_sampled}``
    """
    explainer = create_explainer(model, X_train)

    X_sampled = X_test.sample(
        n=min(SHAP_GLOBAL_SAMPLES, len(X_test)),
        random_state=42,
    )
    shap_values = compute_shap_values(explainer, X_sampled, model)

    is_tabnet = "tabnet" in type(model).__name__.lower()
    plot_data = X_sampled.values if is_tabnet else X_sampled

    # 1. Summary (beeswarm)
    plt.figure()
    shap.summary_plot(shap_values, plot_data, show=False)
    summary_path = SHAP_DIR / f"{model_name}_summary.png"
    plt.savefig(summary_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"  [summary]  {summary_path}")

    # 2. Bar — mean |SHAP| per feature
    plt.figure()
    shap.summary_plot(shap_values, plot_data, plot_type="bar", show=False)
    bar_path = SHAP_DIR / f"{model_name}_bar.png"
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"  [bar]      {bar_path}")

    # 3. Force plot — local explanation
    n_features = X_test.shape[1]
    single_row = X_test.iloc[sample_index]
    sv_single = np.asarray(
        compute_shap_values(
            explainer,
            X_test.iloc[[sample_index]],
            model,
        )
    ).flatten()

    if sv_single.shape[0] == 2 * n_features:
        sv_single = sv_single[n_features:]
    elif sv_single.shape[0] > n_features:
        sv_single = sv_single[:n_features]

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).flatten()[1])

    shap.force_plot(base_val, sv_single, single_row, matplotlib=True, show=False)
    force_path = SHAP_DIR / f"{model_name}_force_idx{sample_index}.png"
    plt.savefig(force_path, dpi=300, bbox_inches="tight")
    plt.close("all")
    print(f"  [force]    {force_path}")

    return {
        "shap_values": shap_values,
        "feature_names": list(X_test.columns),
        "X_sampled": X_sampled,
    }


def main():
    """Pipeline entry point — explain all three models."""
    print("=" * 70)
    print("SHAP EXPLAINABILITY - research-quality outputs")
    print("=" * 70)

    test_data = joblib.load(RESULTS_DIR / "test_data.pkl")
    X_test = test_data["X_test"]
    preprocessed = load_preprocessed()
    X_train = preprocessed["X_train"]

    shap_results: dict = {}
    for name in MODEL_NAMES:
        print(f"\n>> {name}")
        model = joblib.load(MODELS_DIR / f"{name}.pkl")
        result = explain_model(model, X_train, X_test, model_name=name, sample_index=0)
        shap_results[name] = {
            "shap_values": result["shap_values"],
            "feature_names": result["feature_names"],
        }

    joblib.dump(shap_results, RESULTS_DIR / "shap_results.pkl")
    print(f"\nSHAP artefacts saved to {SHAP_DIR}/")
    return shap_results


if __name__ == "__main__":
    main()
