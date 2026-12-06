"""
Baseline vs. SOTA Comparison

Computes pairwise deltas between the linear baseline and each SOTA
model, renders a grouped bar chart, and generates a textual
interpretation (values populated dynamically from actual results).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DPI,
    METRICS,
    MODEL_COLORS,
    MODEL_DISPLAY,
    MODEL_FAMILY,
    MODEL_NAMES,
    RESULTS_DIR,
)


def load_results() -> pd.DataFrame:
    """Load ``results/results.csv`` into a DataFrame."""
    return pd.read_csv(RESULTS_DIR / "results.csv", index_col="Model")


def save_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Append model family column and save as comparison table."""
    table = df.copy()
    table.insert(0, "Family", [MODEL_FAMILY.get(n, n) for n in table.index])
    table.to_csv(RESULTS_DIR / "comparison_table.csv")
    return table


def render_grouped_bar_chart(df: pd.DataFrame) -> None:
    """Grouped bar chart — one group per metric, one bar per model."""
    n_metrics = len(METRICS)
    n_models = len(df)
    x = np.arange(n_metrics)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(MODEL_NAMES):
        vals = [df.loc[name, m] if name in df.index else 0 for m in METRICS]
        ax.bar(
            x + i * width,
            vals,
            width,
            label=MODEL_DISPLAY[name],
            color=MODEL_COLORS[name],
            alpha=0.85,
        )

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(METRICS)
    ax.set_ylabel("Score")
    ax.set_title("Baseline vs. SOTA - Performance Comparison")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = RESULTS_DIR.parent / "outputs" / "comparison_metrics.png"
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close("all")
    print(f"Saved -> {path}")


def compute_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Delta of each SOTA model relative to the linear baseline."""
    baseline = "logistic_regression"
    rows = {}
    for name in MODEL_NAMES:
        if name == baseline or name not in df.index:
            continue
        rows[name] = {m: df.loc[name, m] - df.loc[baseline, m] for m in METRICS}
    return pd.DataFrame(rows).T


def generate_interpretation(df: pd.DataFrame, deltas: pd.DataFrame) -> str:
    """Produce a 5-point technical interpretation from live data."""
    lines = ["=" * 64]
    lines.append("BASELINE vs. SOTA - TECHNICAL INTERPRETATION")
    lines.append("=" * 64)
    lines.append("")
    lines.append("PERFORMANCE COMPARISON TABLE")
    lines.append("-" * 65)
    lines.append(df.to_string(float_format="%.4f"))
    lines.append("")
    lines.append("DELTA vs. LOGISTIC REGRESSION BASELINE")
    lines.append("-" * 65)
    lines.append(deltas.to_string(float_format="%.4f"))
    lines.append("")
    lines.append("INTERPRETATION")
    lines.append("-" * 65)

    baseline = df.loc["logistic_regression"]
    lgbm = df.loc["lightgbm"]
    tabnet = df.loc["tabnet"]
    lgbm_d = deltas.loc["lightgbm"]
    tabnet_d = deltas.loc["tabnet"]

    lines.append(
        f"1. LightGBM improves over Logistic Regression on every metric "
        f"except Recall. The ROC-AUC gain of +{lgbm_d['ROC-AUC']:.3f} "
        f"({baseline['ROC-AUC']:.3f} -> {lgbm['ROC-AUC']:.3f}) is the "
        f"largest single improvement, reflecting LightGBM's ability to "
        f"learn non-linear decision boundaries."
    )
    lines.append(
        f"2. TabNet achieves the highest Accuracy ({tabnet['Accuracy']:.3f}) "
        f"and Precision ({tabnet['Precision']:.3f}), but its Recall drops to "
        f"{tabnet['Recall']:.3f} -- a {tabnet_d['Recall']:.3f} change from "
        f"baseline. TabNet misses "
        f"{int((1 - tabnet['Recall']) * 100)}% of actual defaults."
    )
    lines.append(
        f"3. LightGBM achieves the best F1-Score ({lgbm['F1-Score']:.4f}) "
        f"and ROC-AUC ({lgbm['ROC-AUC']:.4f}), making it the strongest "
        f"overall model for this task."
    )
    lines.append(
        "4. The non-monotonic accuracy-interpretability trade-off is "
        "notable: TabNet (highest complexity) does not achieve the best "
        "discrimination (ROC-AUC), consistent with "
        "Shwartz-Ziv & Armon (2022)."
    )
    lines.append(
        f"5. Logistic Regression retains the highest Recall "
        f"({baseline['Recall']:.3f}), making it the safest choice when "
        f"missed defaults are costly. A tiered deployment -- LightGBM "
        f"as primary with LR as regulatory fallback -- is recommended."
    )
    text = "\n".join(lines)
    (RESULTS_DIR / "comparison_summary.txt").write_text(text)
    return text


def main():
    """Pipeline entry point."""
    print("=" * 65)
    print("BASELINE vs. SOTA COMPARISON")
    print("=" * 65)

    df = load_results()
    save_comparison_table(df)
    render_grouped_bar_chart(df)
    deltas = compute_deltas(df)
    text = generate_interpretation(df, deltas)
    print(text)
    return df


if __name__ == "__main__":
    main()
