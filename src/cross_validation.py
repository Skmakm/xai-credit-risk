"""
Stratified K-Fold Cross-Validation

Runs 5-fold stratified CV for all three models on **raw** (unscaled)
data.  A fresh ``StandardScaler`` is fitted inside each fold's training
partition to prevent information leakage.

Output:
    results/cv_results.csv  - mean +/- std for every metric
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.config import (
    METRICS,
    MODEL_NAMES,
    N_SPLITS,
    RESULTS_DIR,
    SEED,
)
from src.utils import fit_model, make_model, predict

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def cross_validate_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = N_SPLITS,
) -> pd.DataFrame:
    """Stratified k-fold CV for a single model.

    Returns a DataFrame with one row per fold plus aggregate
    ``mean`` and ``std`` rows.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    fold_rows: list[dict] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        scaler = StandardScaler()
        X_tr_s = pd.DataFrame(
            scaler.fit_transform(X_tr),
            columns=X.columns,
            index=X_tr.index,
        )
        X_val_s = pd.DataFrame(
            scaler.transform(X_val),
            columns=X.columns,
            index=X_val.index,
        )

        model = make_model(model_name)
        fit_model(model, X_tr_s, y_tr)

        y_pred, y_proba = predict(model, X_val_s)

        fold_rows.append(
            {
                "Fold": fold,
                "Accuracy": accuracy_score(y_val, y_pred),
                "Precision": precision_score(y_val, y_pred),
                "Recall": recall_score(y_val, y_pred),
                "F1-Score": f1_score(y_val, y_pred),
                "ROC-AUC": roc_auc_score(y_val, y_proba),
            }
        )

        print(
            f"    fold {fold}/{n_splits}  "
            f"A={fold_rows[-1]['Accuracy']:.4f}  "
            f"F1={fold_rows[-1]['F1-Score']:.4f}  "
            f"AUC={fold_rows[-1]['ROC-AUC']:.4f}"
        )

    df = pd.DataFrame(fold_rows)
    mean_row = {"Fold": "mean"}
    std_row = {"Fold": "std"}
    for m in METRICS:
        mean_row[m] = df[m].mean()
        std_row[m] = df[m].std()
    return pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)


def run_cross_validation() -> pd.DataFrame:
    """Run stratified 5-fold CV for all three models and save results.

    Loads raw (unscaled) data so that per-fold scaling is done
    correctly — no leakage from a global scaler.
    """
    from src.data_loader import CreditRiskDataLoader

    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()
    feature_cols = [c for c in data.columns if c != "default"]
    X = data[feature_cols]
    y = data["default"]

    print(
        f"CV data: {X.shape[0]} samples, {X.shape[1]} features, "
        f"{N_SPLITS} folds, seed={SEED}"
    )

    all_results: dict[str, pd.DataFrame] = {}
    for name in MODEL_NAMES:
        print(f"\n  >> {name}")
        all_results[name] = cross_validate_model(name, X, y)

    summary_rows: list[dict] = []
    for name, df in all_results.items():
        mean_row = df[df["Fold"] == "mean"].iloc[0]
        std_row = df[df["Fold"] == "std"].iloc[0]
        row: dict = {"Model": name}
        for m in METRICS:
            row[f"{m} (mean)"] = mean_row[m]
            row[f"{m} (std)"] = std_row[m]
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).set_index("Model")
    col_order = [f"{m} ({s})" for m in METRICS for s in ("mean", "std")]
    summary = summary[col_order]

    csv_path = RESULTS_DIR / "cv_results.csv"
    summary.to_csv(csv_path)

    print("\n" + "=" * 75)
    print(f"STRATIFIED {N_SPLITS}-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 75)
    for name in MODEL_NAMES:
        row = summary.loc[name]
        parts = [f"  {name:<25}"]
        for m in METRICS:
            parts.append(f"{m}={row[f'{m} (mean)']:.4f}+/-{row[f'{m} (std)']:.4f}")
        print("  ".join(parts))
    print(f"\nSaved -> {csv_path}")
    return summary


def main():
    print("=" * 65)
    print("STRATIFIED K-FOLD CROSS-VALIDATION")
    print("=" * 65)
    return run_cross_validation()


if __name__ == "__main__":
    main()
