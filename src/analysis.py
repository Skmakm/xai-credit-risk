"""
Accuracy vs. Interpretability Analysis

Computes an overall interpretability score per model from SHAP
feature-consistency and LIME mean-absolute-contribution, weighted
and divided by model complexity.  Plots the trade-off curve.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR


class XAIAnalysis:
    """Compute and visualise accuracy-interpretability trade-offs."""

    def __init__(self):
        self.model_results: dict | None = None
        self.shap_results: dict | None = None
        self.lime_results: dict | None = None

    def load_results(self) -> tuple:
        """Load persisted SHAP, LIME, and evaluation results."""
        self.model_results = joblib.load(RESULTS_DIR / "quick_results.pkl")
        self.shap_results = joblib.load(RESULTS_DIR / "shap_results.pkl")
        self.lime_results = joblib.load(RESULTS_DIR / "lime_results.pkl")
        print("Loaded all results for analysis")
        return self.model_results, self.shap_results, self.lime_results

    def calculate_interpretability_scores(self) -> dict:
        """Per-model interpretability from SHAP consistency and LIME."""
        complexity_map = {
            "logistic_regression": 1.0,
            "lightgbm": 2.0,
            "tabnet": 3.0,
        }
        scores: dict = {}
        for name in self.model_results:
            shap_score = 0.0
            lime_score = 0.0
            if name in self.shap_results:
                sv = np.array(self.shap_results[name]["shap_values"])
                shap_score = float(np.clip(1 - np.std(np.abs(sv)), 0, 1))
            if name in self.lime_results:
                lime_score = float(
                    np.clip(
                        np.mean(
                            [
                                e["feature_contributions"]["abs_contribution"].mean()
                                for e in self.lime_results[name]
                            ]
                        )
                        / 10,
                        0,
                        1,
                    )
                )
            c = complexity_map.get(name, 2.0)
            scores[name] = {
                "overall_interpretability": (shap_score * 0.6 + lime_score * 0.4) / c,
                "shap_interpretability": shap_score,
                "lime_interpretability": lime_score,
                "model_complexity": c,
            }
        return scores

    def create_accuracy_vs_interpretability_plot(self) -> pd.DataFrame:
        """Scatter plot: interpretability vs. accuracy per model."""
        scores = self.calculate_interpretability_scores()
        rows = []
        for m in self.model_results:
            rows.append(
                {
                    "model": m,
                    "accuracy": self.model_results[m]["accuracy"],
                    "roc_auc": self.model_results[m]["roc_auc"],
                    "interpretability": scores[m]["overall_interpretability"],
                }
            )
        df = pd.DataFrame(rows)

        plt.figure(figsize=(8, 6))
        plt.scatter(df["interpretability"], df["accuracy"], s=200)
        for _, r in df.iterrows():
            plt.text(r["interpretability"], r["accuracy"], r["model"])
        plt.xlabel("Interpretability")
        plt.ylabel("Accuracy")
        plt.title("Accuracy vs Interpretability")
        plt.grid(True)

        out = FIGURES_DIR / "accuracy_vs_interpretability.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)
        plt.close("all")
        return df


def main():
    """Pipeline entry point."""
    print("=" * 80)
    print("COMPREHENSIVE XAI ANALYSIS")
    print("=" * 80)
    analysis = XAIAnalysis()
    analysis.load_results()
    analysis.create_accuracy_vs_interpretability_plot()
    joblib.dump(
        analysis.calculate_interpretability_scores(), RESULTS_DIR / "final_analysis.pkl"
    )
    print("Final analysis saved.")
    return analysis


if __name__ == "__main__":
    main()
