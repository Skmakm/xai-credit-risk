"""
LIME Explainer — instance-level explanations for LR, LightGBM, TabNet

Generates per-instance surrogate model explanations with human-readable
feature-contribution rules and threshold conditions.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from src.config import (
    FIGURES_DIR,
    LIME_INSTANCES,
    LIME_NUM_FEATURES,
    LIME_NUM_SAMPLES,
    MODEL_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.utils import load_preprocessed

FIGURES_DIR.mkdir(exist_ok=True)


class LIMEExplainer:
    """Wrapper around ``LimeTabularExplainer`` for a single model."""

    def __init__(
        self, model, X_train: pd.DataFrame, feature_names: list[str] | None = None
    ):
        self.model = model
        self.feature_names = feature_names or X_train.columns.tolist()
        self.explainer = LimeTabularExplainer(
            X_train.values,
            feature_names=self.feature_names,
            mode="classification",
            random_state=42,
        )

    def explain_instance(
        self,
        instance: np.ndarray,
        num_features: int = LIME_NUM_FEATURES,
        num_samples: int = LIME_NUM_SAMPLES,
    ) -> dict:
        """Explain a single prediction.

        Returns ``{"explanation": ..., "predicted_class": int}``.
        """
        exp = self.explainer.explain_instance(
            instance,
            self.model.predict_proba,
            num_features=num_features,
            num_samples=num_samples,
        )
        pred = self.model.predict(np.array([instance]))[0]
        return {"explanation": exp, "predicted_class": int(pred)}

    def plot(self, exp_result: dict, save_name: str | None = None) -> None:
        """Render and optionally save the LIME pyplot figure."""
        exp_result["explanation"].as_pyplot_figure()
        if save_name:
            path = FIGURES_DIR / save_name
            plt.savefig(path, dpi=300, bbox_inches="tight")
            print("Saved:", path)
        plt.close("all")

    def contributions_df(self, exp_result: dict) -> pd.DataFrame:
        """Return a sorted DataFrame of feature contributions."""
        rows = [
            {"feature": feat, "contribution": val, "abs_contribution": abs(val)}
            for feat, val in exp_result["explanation"].as_list()
        ]
        return pd.DataFrame(rows).sort_values(
            "abs_contribution",
            ascending=False,
        )


def main():
    """Pipeline entry point — explain instances for all models."""
    print("=" * 80)
    print("LIME EXPLANATIONS")
    print("=" * 80)

    test_data = joblib.load(RESULTS_DIR / "test_data.pkl")
    X_test = test_data["X_test"]
    preprocessed = load_preprocessed()
    X_train = preprocessed["X_train"]

    lime_results: dict = {}
    for name in MODEL_NAMES:
        print("\nModel:", name)
        model = joblib.load(MODELS_DIR / f"{name}.pkl")
        explainer = LIMEExplainer(model, X_train)
        results = []
        for i in range(LIME_INSTANCES):
            exp = explainer.explain_instance(X_test.iloc[i].values)
            explainer.plot(exp, f"lime_{name}_{i}.png")
            results.append(
                {
                    "predicted_class": exp["predicted_class"],
                    "feature_contributions": explainer.contributions_df(exp),
                }
            )
        lime_results[name] = results

    joblib.dump(lime_results, RESULTS_DIR / "lime_results.pkl")
    print("Saved LIME results.")
    return lime_results


if __name__ == "__main__":
    main()
