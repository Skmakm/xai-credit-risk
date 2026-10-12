"""
Fairness Audit — disaggregated performance across demographic groups

Evaluates model predictions stratified by gender (x2) and education (x3),
computing Accuracy, Precision, Recall, F1, ROC-AUC, Selection Rate,
and Disparate Impact Ratio per subgroup.

Outputs
-------
results/fairness_report.csv    per-subgroup metrics
results/disparate_impact.csv   pairwise DIR with 80% rule flags
outputs/fairness/fairness_recall_*.png  recall heatmaps
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    DIR_THRESHOLD,
    FAIRNESS_DIR,
    MODEL_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    SENSITIVE_FEATURES,
)
from src.utils import align_indices, load_preprocessed, load_raw_test_split, predict

FAIRNESS_DIR.mkdir(parents=True, exist_ok=True)


def _subgroup_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict | None:
    """Compute metrics for a single demographic subgroup."""
    if len(y_true) < 5:
        return None
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": (
            roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else np.nan
        ),
        "Selection Rate": float(y_pred.mean()),
    }


def audit_feature(
    model,
    model_name: str,
    X_test_raw: pd.DataFrame,
    y_test_raw: pd.Series,
    X_test_scaled: pd.DataFrame,
    feature: str,
    label_map: dict,
) -> pd.DataFrame:
    """Compute per-subgroup metrics for one demographic feature."""
    groups = X_test_raw[feature].map(label_map)
    rows: list[dict] = []
    for grp in sorted(groups.dropna().unique()):
        mask = groups == grp
        if mask.sum() < 5:
            continue
        y_p, y_proba = predict(model, X_test_scaled[mask])
        m = _subgroup_metrics(y_test_raw[mask], y_p, y_proba)
        if m is None:
            continue
        m.update(Model=model_name, Feature=feature, Group=grp, Count=int(mask.sum()))
        rows.append(m)
    return pd.DataFrame(rows)


def compute_disparate_impact(df: pd.DataFrame) -> pd.DataFrame:
    """DIR = selection_rate(unprivileged) / selection_rate(privileged)."""
    results: list[dict] = []
    for (model, feature), grp in df.groupby(["Model", "Feature"]):
        rates = grp.set_index("Group")["Selection Rate"]
        if len(rates) < 2:
            continue
        priv = rates.idxmax()
        for unpriv in rates.index:
            if unpriv == priv:
                continue
            dir_val = rates[unpriv] / rates[priv] if rates[priv] > 0 else np.nan
            results.append(
                {
                    "Model": model,
                    "Feature": feature,
                    "Privileged": priv,
                    "Unprivileged": unpriv,
                    "DIR": round(dir_val, 4),
                    "Flag": "FAIL" if dir_val < DIR_THRESHOLD else "PASS",
                }
            )
    return pd.DataFrame(results)


def plot_fairness_heatmap(report_df: pd.DataFrame, save_dir) -> None:
    """Recall heatmap per demographic feature."""
    from pathlib import Path

    import seaborn as sns

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for feature in report_df["Feature"].unique():
        sub = report_df[report_df["Feature"] == feature]
        pivot = sub.pivot_table(index="Model", columns="Group", values="Recall")
        fig, ax = plt.subplots(
            figsize=(8, 3 + 0.5 * len(pivot.columns)),
        )
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            vmin=0.2,
            vmax=0.8,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title(f"Recall by {feature} - Fairness Audit")
        plt.tight_layout()
        path = save_dir / f"fairness_recall_{feature}.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  [plot] {path}")


def run_fairness_audit() -> pd.DataFrame:
    """Audit all models on gender and education."""
    print("Loading raw data and reproducing test split...")
    X_test_raw, y_test_raw = load_raw_test_split()
    pre = load_preprocessed()
    X_test_scaled = pre["X_test"]
    X_test_raw = align_indices(X_test_raw, X_test_scaled)
    y_test_raw = y_test_raw.loc[X_test_scaled.index]

    all_rows: list[pd.DataFrame] = []
    for model_name in MODEL_NAMES:
        print(f"\n  >> {model_name}")
        model = joblib.load(MODELS_DIR / f"{model_name}.pkl")
        for feat, label_map in SENSITIVE_FEATURES.items():
            all_rows.append(
                audit_feature(
                    model,
                    model_name,
                    X_test_raw,
                    y_test_raw,
                    X_test_scaled,
                    feat,
                    label_map,
                )
            )

    report = pd.concat(all_rows, ignore_index=True)
    col_order = [
        "Model",
        "Feature",
        "Group",
        "Count",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
        "Selection Rate",
    ]
    report = report[col_order]

    csv_path = RESULTS_DIR / "fairness_report.csv"
    report.to_csv(csv_path, index=False)
    print(f"\nSaved -> {csv_path}")

    dir_df = compute_disparate_impact(report)
    dir_df.to_csv(RESULTS_DIR / "disparate_impact.csv", index=False)
    print(f"Saved -> {RESULTS_DIR / 'disparate_impact.csv'}")

    plot_fairness_heatmap(report, FAIRNESS_DIR)

    print("\n" + "=" * 75)
    print("FAIRNESS AUDIT SUMMARY")
    print("=" * 75)
    for (model, feature), grp in report.groupby(["Model", "Feature"]):
        print(f"\n  {model} | {feature}")
        for _, row in grp.iterrows():
            print(
                f"    {row['Group']:<15} n={row['Count']:>5}  "
                f"Recall={row['Recall']:.3f}  "
                f"F1={row['F1-Score']:.3f}  "
                f"SelRate={row['Selection Rate']:.3f}"
            )
    return report


def main():
    print("=" * 65)
    print("FAIRNESS AUDIT - DEMOGRAPHIC DISAGGREGATION")
    print("=" * 65)
    return run_fairness_audit()


if __name__ == "__main__":
    main()
