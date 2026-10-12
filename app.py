"""
Explainable AI Credit Risk Predictor - Streamlit Application

Production-quality interactive demo that loads a trained LightGBM
model, accepts structured client data, renders a credit-decision
prediction with probability, and explains the decision using SHAP
feature contributions.
"""

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import shap

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

PAY_STATUS_OPTIONS = {
    -2: "No consumption",
    -1: "Paid in full",
    0: "Revolving credit",
    1: "1 month delay",
    2: "2 months",
    3: "3 months",
    4: "4 months",
    5: "5 months",
    6: "6 months",
    7: "7 months",
    8: "8 months",
    9: "9+ months",
}

MONTHS = ["Sep 2005", "Aug 2005", "Jul 2005", "Jun 2005", "May 2005", "Apr 2005"]

FEATURE_LABELS = {
    "x1": "Credit Limit (NT$)",
    "x2": "Gender",
    "x3": "Education",
    "x4": "Marital Status",
    "x5": "Age (years)",
}

for _i, _m in enumerate(MONTHS):
    FEATURE_LABELS[f"x{_i + 6}"] = f"Repayment Status - {_m}"
    FEATURE_LABELS[f"x{_i + 12}"] = f"Bill Amount - {_m} (NT$)"
    FEATURE_LABELS[f"x{_i + 18}"] = f"Previous Payment - {_m} (NT$)"

SHORT_LABELS = {
    "x1": "Credit Limit",
    "x2": "Gender",
    "x3": "Education",
    "x4": "Marital Status",
    "x5": "Age",
}

for _i, _m in enumerate(MONTHS):
    _short = _m[:3]
    SHORT_LABELS[f"x{_i + 6}"] = f"Repay {_short}"
    SHORT_LABELS[f"x{_i + 12}"] = f"Bill {_short}"
    SHORT_LABELS[f"x{_i + 18}"] = f"Paid {_short}"

REPAY_COLS = ["x6", "x7", "x8", "x9", "x10", "x11"]
BILL_COLS = ["x12", "x13", "x14", "x15", "x16", "x17"]
PAY_COLS = ["x18", "x19", "x20", "x21", "x22", "x23"]
ALL_COLS = [f"x{i}" for i in range(1, 24)]

RESULTS_DIR = BASE_DIR / "results"

DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "lightgbm": "LightGBM",
    "tabnet": "TabNet",
}


@st.cache_data
def load_results():
    path = RESULTS_DIR / "results.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col="Model")


@st.cache_data
def load_fairness():
    path = RESULTS_DIR / "fairness_report.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_resource
def _load_roc_auc():
    path = RESULTS_DIR / "quick_results.pkl"
    if not path.exists():
        return None
    raw = joblib.load(path)
    if "lightgbm" in raw:
        return raw["lightgbm"]["roc_auc"]
    return None


@st.cache_resource
def load_model():
    path = MODELS_DIR / "lightgbm.pkl"
    if not path.exists():
        st.error("Trained model not found. Run `python main.py` first.")
        st.stop()
    return joblib.load(path)


@st.cache_resource
def load_preprocessor():
    path = DATA_DIR / "preprocessor.pkl"
    if not path.exists():
        st.error("Preprocessor not found. Run `python main.py` first.")
        st.stop()
    return joblib.load(path)


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


def collect_inputs() -> dict:
    inputs = {}

    with st.sidebar.expander("Client Profile", expanded=True):
        inputs["x1"] = st.number_input(
            FEATURE_LABELS["x1"],
            min_value=10_000,
            max_value=1_000_000,
            value=50_000,
            step=10_000,
        )
        inputs["x2"] = st.selectbox(
            FEATURE_LABELS["x2"],
            options=[2, 1],
            format_func=lambda v: "Female" if v == 2 else "Male",
        )
        inputs["x3"] = st.selectbox(
            FEATURE_LABELS["x3"],
            options=[1, 2, 3, 4],
            format_func=lambda v: {
                1: "Graduate School",
                2: "University",
                3: "High School",
                4: "Others",
            }[v],
        )
        inputs["x4"] = st.selectbox(
            FEATURE_LABELS["x4"],
            options=[1, 2, 3],
            format_func=lambda v: {
                1: "Married",
                2: "Single",
                3: "Others",
            }[v],
        )
        inputs["x5"] = st.slider(
            FEATURE_LABELS["x5"],
            min_value=18,
            max_value=80,
            value=34,
        )

    with st.sidebar.expander("Repayment History (6 months)"):
        for col, month in zip(REPAY_COLS, MONTHS, strict=False):
            inputs[col] = st.selectbox(
                month,
                options=list(PAY_STATUS_OPTIONS.keys()),
                format_func=lambda v: PAY_STATUS_OPTIONS[v],
                index=2,
            )

    with st.sidebar.expander("Monthly Bill Amounts (NT$)"):
        for col, month in zip(BILL_COLS, MONTHS, strict=False):
            inputs[col] = st.number_input(
                month,
                min_value=-500_000,
                max_value=2_000_000,
                value=10_000,
                step=1_000,
            )

    with st.sidebar.expander("Monthly Payment Amounts (NT$)"):
        for col, month in zip(PAY_COLS, MONTHS, strict=False):
            inputs[col] = st.number_input(
                month,
                min_value=0,
                max_value=2_000_000,
                value=5_000,
                step=1_000,
            )

    return inputs


def predict(model, preprocessor, raw_inputs: dict):
    try:
        df = pd.DataFrame([raw_inputs], columns=ALL_COLS)
        X_scaled = preprocessor.transform(df)
        proba = model.predict_proba(X_scaled)[0]
        prob_default = float(proba[1])
        label = "Reject" if prob_default >= 0.5 else "Approve"
        return label, prob_default
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return None, None


def render_shap_chart(explainer, preprocessor, raw_inputs: dict):
    try:
        df = pd.DataFrame([raw_inputs], columns=ALL_COLS)
        X_scaled = preprocessor.transform(df)

        sv = np.asarray(explainer.shap_values(X_scaled)).flatten()

        contrib = (
            pd.DataFrame(
                {
                    "Feature": [SHORT_LABELS.get(c, c) for c in X_scaled.columns],
                    "Raw": list(X_scaled.columns),
                    "SHAP": sv,
                    "Abs_SHAP": np.abs(sv),
                }
            )
            .sort_values("Abs_SHAP", ascending=True)
            .tail(10)
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in contrib["SHAP"]]
        ax.barh(
            contrib["Feature"],
            contrib["SHAP"],
            color=colors,
            height=0.6,
        )
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_xlabel("SHAP Value (impact on default probability)")
        ax.set_title("Top 10 Feature Contributions")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for y_pos, (_, row) in enumerate(contrib.iterrows()):
            val = row["SHAP"]
            offset = 0.01 if val >= 0 else -0.01
            ha = "left" if val >= 0 else "right"
            ax.text(val + offset, y_pos, f"{val:+.3f}", va="center", ha=ha, fontsize=8)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            "Red = increases default risk  |  "
            "Green = decreases default risk  |  "
            "Bar length = magnitude of contribution"
        )

        st.markdown(
            "Positive values **increase** default risk.  "
            "Negative values **decrease** default risk."
        )

        top3 = contrib.sort_values("Abs_SHAP", ascending=False).head(3)
        bullets = []
        for _, row in top3.iterrows():
            direction = "increases" if row["SHAP"] > 0 else "decreases"
            bullets.append(
                f"**{row['Feature']}** {direction} risk (SHAP = {row['SHAP']:+.3f})"
            )
        st.markdown("\n".join(f"- {b}" for b in bullets))

        return contrib
    except Exception as e:
        st.error(f"SHAP explanation failed: {e}")
        return None


def render_model_explanation():
    with st.expander("Why Explainability Matters"):
        st.markdown(
            "- Helps financial institutions **justify** automated credit decisions to customers and auditors.\n"
            "- Ensures **transparency and fairness** by revealing which factors drive each prediction.\n"
            "- Supports **regulatory compliance** with the EU AI Act and GDPR Article 22 (right to explanation)."
        )

    st.markdown("### How This Model Makes Decisions")
    st.markdown(
        "This application uses a **LightGBM** gradient-boosted decision tree "
        "trained on the UCI Credit Card Default dataset (30,000 clients, 23 "
        "features). The model learns patterns from historical repayment "
        "behaviour to estimate the probability that a client will default "
        "in the next billing cycle."
    )

    with st.expander("Key Features the Model Relies On"):
        st.markdown(
            "- **Repayment status** (most recent months carry the most "
            "weight) \u2014 any delay flag \u2265 2 significantly raises "
            "the predicted risk.\n"
            "- **Credit utilisation** \u2014 high bill amounts relative to "
            "the credit limit signal financial stress.\n"
            "- **Payment consistency** \u2014 clients who pay near their "
            "full balance each month are predicted as low risk.\n"
            "- **Demographics** (age, education, marital status) contribute "
            "marginally; the model is primarily behaviour-driven."
        )

    with st.expander("What are SHAP Values?"):
        st.markdown(
            "**SHAP** (SHapley Additive exPlanations) is a game-theory "
            "framework that fairly distributes the prediction credit among "
            "input features.\n\n"
            "- **Positive SHAP value** \u2192 pushes the prediction "
            "*toward* default.\n"
            "- **Negative SHAP value** \u2192 pushes the prediction "
            "*away from* default.\n"
            "- **Magnitude** \u2192 how strongly that feature influenced "
            "this specific prediction.\n\n"
            "The chart above shows only the **top 10** features for "
            "readability, but every feature contributes to the final score."
        )

    with st.expander("Limitations & Ethical Note"):
        st.markdown(
            "- The model was trained on a single Taiwanese credit card "
            "dataset (2005). Generalisation to other populations or time "
            "periods is not guaranteed.\n"
            "- Demographic features (gender, education, marital status) "
            "are included for completeness but have limited predictive "
            "power. Production systems should audit for disparate impact "
            "before deployment.\n"
            "- Predictions are **probabilistic estimates**, not certainties. "
            "A 30% default probability still means 7 out of 10 such clients "
            "repay successfully."
        )


def render_model_comparison():
    results = load_results()
    if results is None:
        return

    st.markdown("### Model Comparison")
    st.markdown(
        "Performance of all three models on the held-out test set "
        "(6,000 clients). **Bold** = best in column."
    )

    show = results[["Accuracy", "ROC-AUC"]].copy()
    show.index = [DISPLAY_NAMES.get(n, n) for n in show.index]

    best_acc = show["Accuracy"].idxmax()
    best_auc = show["ROC-AUC"].idxmax()

    rows = []
    for name in show.index:
        acc = show.loc[name, "Accuracy"]
        auc = show.loc[name, "ROC-AUC"]
        rows.append(
            {
                "Model": name,
                "Accuracy": f"**{acc:.3f}**" if name == best_acc else f"{acc:.3f}",
                "ROC-AUC": f"**{auc:.3f}**" if name == best_auc else f"{auc:.3f}",
            }
        )

    st.table(pd.DataFrame(rows).set_index("Model"))

    if best_acc == best_auc:
        st.success(f"Best overall: **{best_acc}** (highest Accuracy and ROC-AUC)")
    else:
        st.info(f"Best Accuracy: **{best_acc}**  |  Best ROC-AUC: **{best_auc}**")


def render_fairness_analysis():
    df = load_fairness()
    if df is None:
        return

    st.markdown("### Fairness Analysis")
    st.markdown(
        "How each model's predicted default rate compares across "
        "demographic groups. Large gaps may indicate bias."
    )

    feature_labels = {"x2": "Gender", "x3": "Education"}

    for feat, label in feature_labels.items():
        sub = df[df["Feature"] == feat].copy()
        sub["Model"] = sub["Model"].map(DISPLAY_NAMES)

        st.markdown(f"**{label}**")

        pivot = sub.pivot(index="Model", columns="Group", values="Selection Rate")
        pivot = pivot.reindex(
            [
                DISPLAY_NAMES[n]
                for n in ["logistic_regression", "lightgbm", "tabnet"]
                if DISPLAY_NAMES[n] in pivot.index
            ]
        )

        groups = list(pivot.columns)
        n_groups = len(groups)
        n_models = len(pivot)
        x = np.arange(n_groups)
        width = 0.8 / n_models

        fig, ax = plt.subplots(figsize=(7, 3.5))
        for i, model_name in enumerate(pivot.index):
            vals = pivot.loc[model_name].values
            ax.bar(x + i * width, vals, width, label=model_name, alpha=0.85)

        ax.set_xticks(x + width * (n_models - 1) / 2)
        ax.set_xticklabels(groups)
        ax.set_ylabel("Predicted Default Rate")
        ax.set_ylim(0, pivot.values.max() * 1.25)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        largest_gap = sub.groupby("Group")["Selection Rate"].mean().agg(["max", "min"])
        gap = largest_gap["max"] - largest_gap["min"]
        high_group = sub.groupby("Group")["Selection Rate"].mean().idxmax()
        low_group = sub.groupby("Group")["Selection Rate"].mean().idxmin()

        if gap < 0.05:
            verdict = (
                f"No significant bias across {label.lower()} groups (gap = {gap:.1%})."
            )
            st.success(verdict)
        elif gap < 0.15:
            verdict = (
                f"Moderate gap across {label.lower()} groups "
                f"({gap:.1%}): **{high_group}** has a higher "
                f"predicted default rate than **{low_group}**."
            )
            st.warning(verdict)
        else:
            verdict = (
                f"Notable gap across {label.lower()} groups "
                f"({gap:.1%}): **{high_group}** has a substantially "
                f"higher predicted default rate than **{low_group}**."
            )
            st.error(verdict)


def main():
    st.set_page_config(
        page_title="XAI Credit Risk Predictor",
        page_icon="\U0001f3e6",
        layout="wide",
    )

    model = load_model()
    preprocessor = load_preprocessor()
    explainer = load_explainer(model)

    st.sidebar.title("Client Information")
    st.sidebar.markdown("Fill in the client profile below, then press **Predict**.")
    raw_inputs = collect_inputs()
    predict_clicked = st.sidebar.button(
        "Predict", type="primary", use_container_width=True
    )

    st.title("Explainable AI Credit Risk Predictor")
    st.markdown(
        "An interactive tool that predicts credit default risk and "
        "explains **why** using SHAP feature attributions."
    )
    st.divider()

    if predict_clicked:
        label, prob = predict(model, preprocessor, raw_inputs)
        if label is None:
            return

        col1, col2, col3 = st.columns([1, 1, 1])

        with col1:
            if label == "Approve":
                st.success(f"**Decision: {label}**")
            else:
                st.error(f"**Decision: {label}**")

        with col2:
            st.metric("Default Probability", f"{prob:.1%}")

        with col3:
            certainty = abs(prob - 0.5) / 0.5
            st.metric(
                "Decision Certainty",
                f"{certainty:.0%}",
                help=(
                    "How far the predicted probability is from the "
                    "50 % decision boundary.  0 % = the model is "
                    "maximally uncertain (exactly on the threshold); "
                    "100 % = the model is maximally certain "
                    "(probability near 0 % or 100 %).  Calculated as "
                    "|P(default) - 0.5| / 0.5."
                ),
            )

        if prob < 0.3:
            bar_color = "green"
        elif prob < 0.5:
            bar_color = "orange"
        else:
            bar_color = "red"

        pct = prob * 100
        st.markdown(
            '<div style="background:#eee;border-radius:6px;'
            'overflow:hidden;height:24px;">'
            f'<div style="width:{pct:.1f}%;background:{bar_color};'
            'height:24px;"></div></div>',
            unsafe_allow_html=True,
        )
        roc_auc = _load_roc_auc()
        auc_str = f"ROC-AUC {roc_auc:.3f}" if roc_auc else "ROC-AUC N/A"
        st.caption(
            f"Default risk: {prob:.1%}  |  "
            f"Threshold: 50%  |  "
            f"Model: LightGBM ({auc_str})"
        )

        st.divider()
        st.markdown("### Feature Contribution Analysis (SHAP)")
        render_shap_chart(explainer, preprocessor, raw_inputs)
        st.divider()

    render_model_explanation()

    render_model_comparison()

    render_fairness_analysis()

    st.divider()
    st.markdown(
        "<small>Built for research and demonstration purposes. "
        "Not intended for real credit decisions.</small>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
