"""
README Image Generator

Produces three publication-ready plots for the project README:
  1. Combined SHAP summary across models
  2. Feature importance comparison
  3. Model performance comparison
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DPI,
    IMAGES_DIR,
    METRICS,
    MODEL_COLORS,
    MODEL_DISPLAY,
    MODEL_NAMES,
    RESULTS_DIR,
)

IMAGES_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_DISPLAY: dict[str, str] = {
    "x1": "Credit Limit",
    "x2": "Gender",
    "x3": "Education",
    "x4": "Marital Status",
    "x5": "Age",
    "x6": "Repay Sep",
    "x7": "Repay Aug",
    "x8": "Repay Jul",
    "x9": "Repay Jun",
    "x10": "Repay May",
    "x11": "Repay Apr",
    "x12": "Bill Sep",
    "x13": "Bill Aug",
    "x14": "Bill Jul",
    "x15": "Bill Jun",
    "x16": "Bill May",
    "x17": "Bill Apr",
    "x18": "Pay Sep",
    "x19": "Pay Aug",
    "x20": "Pay Jul",
    "x21": "Pay Jun",
    "x22": "Pay May",
    "x23": "Pay Apr",
}


def _top_features(shap_values, feature_names, k: int = 10):
    """Return the top-k features by mean |SHAP|."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    indices = np.argsort(mean_abs)[::-1][:k]
    return [(feature_names[i], mean_abs[i]) for i in indices]


def generate_shap_summary() -> None:
    """Combined top-10 SHAP feature importance across models."""
    shap_results = joblib.load(RESULTS_DIR / "shap_results.pkl")

    all_feats: dict[str, dict[str, float]] = {}
    for name in MODEL_NAMES:
        sv = np.array(shap_results[name]["shap_values"])
        fn = shap_results[name]["feature_names"]
        for feat, val in _top_features(sv, fn, k=10):
            all_feats.setdefault(feat, {})[name] = val

    top_feats = sorted(all_feats.keys(), key=lambda f: -max(all_feats[f].values()))[:10]

    x = np.arange(len(top_feats))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(MODEL_NAMES):
        vals = [all_feats.get(f, {}).get(name, 0) for f in top_feats]
        labels = [FEATURE_DISPLAY.get(f, f) for f in top_feats]
        ax.bar(
            x + i * width,
            vals,
            width,
            label=MODEL_DISPLAY[name],
            color=MODEL_COLORS[name],
            alpha=0.85,
        )

    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Mean |SHAP|")
    ax.set_title("Top 10 Features by SHAP Importance (All Models)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "shap_summary.png", dpi=DPI, bbox_inches="tight")
    plt.close("all")
    print("Saved:", IMAGES_DIR / "shap_summary.png")


def generate_feature_importance() -> None:
    """Horizontal bar chart — per-model top-10."""
    shap_results = joblib.load(RESULTS_DIR / "shap_results.pkl")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)

    for ax, name in zip(axes, MODEL_NAMES, strict=False):
        sv = np.array(shap_results[name]["shap_values"])
        fn = shap_results[name]["feature_names"]
        top = _top_features(sv, fn, k=10)
        labels = [FEATURE_DISPLAY.get(f, f) for f, _ in reversed(top)]
        vals = [v for _, v in reversed(top)]
        ax.barh(labels, vals, color=MODEL_COLORS[name], alpha=0.85)
        ax.set_title(MODEL_DISPLAY[name])
        ax.set_xlabel("Mean |SHAP|")

    plt.suptitle("Feature Importance by Model")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "feature_importance.png", dpi=DPI, bbox_inches="tight")
    plt.close("all")
    print("Saved:", IMAGES_DIR / "feature_importance.png")


def generate_model_comparison() -> None:
    """Grouped bar chart of all metrics across models."""
    df = pd.read_csv(RESULTS_DIR / "results.csv", index_col="Model")
    n_metrics = len(METRICS)
    x = np.arange(n_metrics)
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(MODEL_NAMES):
        vals = [df.loc[name, m] for m in METRICS]
        ax.bar(
            x + i * width,
            vals,
            width,
            label=MODEL_DISPLAY[name],
            color=MODEL_COLORS[name],
            alpha=0.85,
        )

    ax.set_xticks(x + width)
    ax.set_xticklabels(METRICS)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "model_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close("all")
    print("Saved:", IMAGES_DIR / "model_comparison.png")


def main():
    """Pipeline entry point."""
    print("=" * 65)
    print("GENERATING README IMAGES")
    print("=" * 65)
    generate_shap_summary()
    generate_feature_importance()
    generate_model_comparison()


if __name__ == "__main__":
    main()
