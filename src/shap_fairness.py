"""
SHAP-Based Fairness Analysis

Decomposes model behaviour across demographic groups by comparing mean
SHAP values for every feature between gender (x2) and education (x3)
subgroups.  Features where the absolute SHAP gap exceeds a threshold
are flagged as DIRECT_BIAS (the sensitive feature itself) or
PROXY_BIAS (a non-sensitive feature acting as proxy).

Outputs
-------
results/shap_fairness_report.csv   per-group mean SHAP + predictions
results/shap_fairness_summary.csv  pairwise gap analysis with flags
outputs/fairness/shap_fairness_*.png  grouped bar visualisations
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    BIAS_THRESHOLD,
    FAIRNESS_DIR,
    MODEL_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    SENSITIVE_FEATURES,
    SHAP_FAIRNESS_SAMPLES,
)
from src.utils import (
    align_indices,
    compute_shap_values,
    create_explainer,
    load_preprocessed,
    load_raw_test_split,
    predict,
)

FAIRNESS_DIR.mkdir(parents=True, exist_ok=True)


def fairness_analysis(
    model,
    X_test: pd.DataFrame,
    sensitive_features: dict[str, dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SHAP-based fairness analysis for a single model.

    Parameters
    ----------
    model              : fitted classifier
    X_test             : scaled test features
    sensitive_features : ``{column: {raw_value: group_label}}``

    Returns
    -------
    ``(report_df, summary_df)``
    """
    preprocessed = load_preprocessed()
    X_train = preprocessed["X_train"]

    X_test_raw, _ = load_raw_test_split()
    X_test_raw = align_indices(X_test_raw, X_test)

    explainer = create_explainer(model, X_train)

    n = min(SHAP_FAIRNESS_SAMPLES, len(X_test))
    X_sampled = X_test.sample(n=n, random_state=42)
    X_raw_sampled = X_test_raw.loc[X_sampled.index]

    shap_values = compute_shap_values(explainer, X_sampled, model)
    feature_names = list(X_test.columns)

    pos_map = {idx: pos for pos, idx in enumerate(X_sampled.index)}
    y_proba = predict(model, X_sampled)[1]

    report_rows: list[dict] = []
    for sens_col, label_map in sensitive_features.items():
        raw_vals = X_raw_sampled[sens_col]
        groups = raw_vals.map(label_map).dropna()
        for grp_name in sorted(groups.unique()):
            idx = groups[groups == grp_name].index
            positions = [pos_map[i] for i in idx]
            grp_shap = shap_values[positions]
            for j, feat in enumerate(feature_names):
                report_rows.append(
                    {
                        "Sensitive Feature": sens_col,
                        "Group": grp_name,
                        "Feature": feat,
                        "Mean SHAP": float(np.mean(grp_shap[:, j])),
                        "Mean |SHAP|": float(np.mean(np.abs(grp_shap[:, j]))),
                        "Mean Prediction": float(np.mean(y_proba[positions])),
                        "N": len(idx),
                    }
                )

    report_df = pd.DataFrame(report_rows)

    summary_rows: list[dict] = []
    for sens_col in sensitive_features:
        sub = report_df[report_df["Sensitive Feature"] == sens_col]
        group_names = sorted(sub["Group"].unique())
        if len(group_names) < 2:
            continue
        ref_group = group_names[0]
        ref_data = sub[sub["Group"] == ref_group]
        for other in group_names[1:]:
            other_data = sub[sub["Group"] == other]
            for feat in sub["Feature"].unique():
                ref_row = ref_data[ref_data["Feature"] == feat]
                oth_row = other_data[other_data["Feature"] == feat]
                if ref_row.empty or oth_row.empty:
                    continue
                ref_shap = ref_row["Mean SHAP"].values[0]
                oth_shap = oth_row["Mean SHAP"].values[0]
                gap = oth_shap - ref_shap
                ref_pred = ref_row["Mean Prediction"].values[0]
                oth_pred = oth_row["Mean Prediction"].values[0]
                is_sensitive = feat == sens_col
                flag = (
                    "DIRECT_BIAS"
                    if is_sensitive and abs(gap) >= BIAS_THRESHOLD
                    else "PROXY_BIAS"
                    if not is_sensitive and abs(gap) >= BIAS_THRESHOLD
                    else "OK"
                )
                summary_rows.append(
                    {
                        "Sensitive Feature": sens_col,
                        "Group A": ref_group,
                        "Group B": other,
                        "Feature": feat,
                        "Mean SHAP (A)": round(ref_shap, 4),
                        "Mean SHAP (B)": round(oth_shap, 4),
                        "Gap (B - A)": round(gap, 4),
                        "Abs Gap": round(abs(gap), 4),
                        "Pred Prob (A)": round(ref_pred, 4),
                        "Pred Prob (B)": round(oth_pred, 4),
                        "Pred Gap": round(oth_pred - ref_pred, 4),
                        "Flag": flag,
                    }
                )

    return report_df, pd.DataFrame(summary_rows)


def plot_shap_fairness(
    report_df: pd.DataFrame,
    model_name: str,
    save_dir,
) -> None:
    """Grouped bar plot: top-10 features by absolute SHAP gap."""
    for sens_col in report_df["Sensitive Feature"].unique():
        sub = report_df[report_df["Sensitive Feature"] == sens_col]
        mean_abs = sub.groupby("Feature")["Mean |SHAP|"].mean()
        top_feats = mean_abs.nlargest(10).index.tolist()
        plot_data = sub[sub["Feature"].isin(top_feats)]
        groups = sorted(plot_data["Group"].unique())
        n_groups = len(groups)

        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(top_feats))
        bar_width = 0.8 / n_groups

        for gi, grp in enumerate(groups):
            grp_data = plot_data[plot_data["Group"] == grp]
            vals = [
                grp_data[grp_data["Feature"] == f]["Mean SHAP"].values[0]
                for f in top_feats
            ]
            offset = (gi - n_groups / 2 + 0.5) * bar_width
            ax.bar(x + offset, vals, bar_width, label=grp, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(top_feats, rotation=45, ha="right")
        ax.set_ylabel("Mean SHAP Value")
        ax.set_title(
            f"SHAP Fairness: {model_name} | {sens_col}\n(Top 10 Features by Group)"
        )
        ax.legend(title="Group")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        safe = model_name.replace(" ", "_").lower()
        path = save_dir / f"shap_fairness_{safe}_{sens_col}.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close("all")
        print(f"  [plot] {path}")


def run_shap_fairness():
    """Run SHAP-based fairness analysis for all three models."""
    preprocessed = load_preprocessed()
    X_test = preprocessed["X_test"]

    all_reports: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []

    for name in MODEL_NAMES:
        print(f"\n  >> {name}")
        model = joblib.load(MODELS_DIR / f"{name}.pkl")
        report_df, summary_df = fairness_analysis(
            model,
            X_test,
            SENSITIVE_FEATURES,
        )
        report_df.insert(0, "Model", name)
        summary_df.insert(0, "Model", name)
        all_reports.append(report_df)
        all_summaries.append(summary_df)
        plot_shap_fairness(report_df, name, FAIRNESS_DIR)

    full_report = pd.concat(all_reports, ignore_index=True)
    full_summary = pd.concat(all_summaries, ignore_index=True)

    rp = RESULTS_DIR / "shap_fairness_report.csv"
    sp = RESULTS_DIR / "shap_fairness_summary.csv"
    full_report.to_csv(rp, index=False)
    full_summary.to_csv(sp, index=False)
    print(f"\nSaved -> {rp}")
    print(f"Saved -> {sp}")

    print("\n" + "=" * 80)
    print("SHAP FAIRNESS ANALYSIS - BIAS SUMMARY")
    print("=" * 80)
    for name in MODEL_NAMES:
        sub = full_summary[full_summary["Model"] == name]
        for sens_col in SENSITIVE_FEATURES:
            sens_sub = sub[sub["Sensitive Feature"] == sens_col]
            flagged = sens_sub[sens_sub["Flag"] != "OK"]
            groups_in = sorted(
                set(sens_sub["Group A"].tolist() + sens_sub["Group B"].tolist())
            )
            print(f"\n  {name} | {sens_col} ({' vs '.join(groups_in)})")
            if flagged.empty:
                print(f"    No bias detected (all gaps < {BIAS_THRESHOLD:.3f})")
            else:
                for _, r in flagged.iterrows():
                    print(
                        f"    {r['Flag']:<14} {r['Feature']:<6} "
                        f"gap={r['Gap (B - A)']:+.4f} "
                        f"pred_gap={r['Pred Gap']:+.4f}"
                    )

    return full_report, full_summary


def main():
    print("=" * 65)
    print("SHAP-BASED FAIRNESS ANALYSIS")
    print("=" * 65)
    return run_shap_fairness()


if __name__ == "__main__":
    main()
