# Explainable AI for Credit Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue)

![Status](https://img.shields.io/badge/Status-Production-green)

![ML](https://img.shields.io/badge/Machine%20Learning-XAI-orange)

![License](https://img.shields.io/badge/License-MIT-green)

## 📊 Highlights
- 3 ML models benchmarked: Logistic Regression, LightGBM, TabNet
- SHAP (global + local) and LIME explainability
- Fairness audit using Disparate Impact Ratio (DIR)
- SHAP-based bias decomposition across demographics
- Interactive Streamlit web application

A reproducible research framework that benchmarks **Logistic Regression**, **LightGBM**, and **TabNet** on the UCI Credit Card Default dataset (30,000 clients, 22.1% default rate), applies **SHAP** and **LIME** explainability to all three architectures, and conducts a **dual fairness audit** — performance disaggregation and SHAP-based bias decomposition — across gender and education subgroups. The pipeline is validated with stratified 5-fold cross-validation (per-fold scaling, no leakage) and produces regulator-ready audit trails including force plots, disparate impact ratios, and feature-level bias flags.

**Key result**: LightGBM achieves the best F1 (0.533) and ROC-AUC (0.772), but TabNet is the most gender-fair model (no SHAP bias flag) — demonstrating that accuracy and fairness do not always align.

---

## Table of Contents

- [Methodology](#methodology)
- [Results](#results)
- [Cross-Validation](#cross-validation)
- [Explainability (SHAP + LIME)](#explainability-shap--lime)
- [Fairness Analysis](#fairness-analysis)
- [Key Insights](#key-insights)
- [Interactive Demo](#interactive-demo)
- [Reproduction Steps](#reproduction-steps)
- [Project Structure](#project-structure)
- [License](#license)

---

## Methodology

### 1. Data Preprocessing

| Step | Detail |
|:---|:---|
| **Dataset** | UCI Credit Card Default (30,000 instances, 23 features) via OpenML |
| **Target** | Binary — default payment next month (22.1% positive class) |
| **Missing values** | None detected; dataset is fully populated |
| **Feature scaling** | `StandardScaler` fitted on training split only (no data leakage) |
| **Class imbalance** | Addressed via `class_weight="balanced"` (Logistic Regression, LightGBM) |
| **Split strategy** | 80 / 20 stratified train-test split (`random_state=42`) |

### 2. Model Selection

Three classifiers spanning the interpretability–performance spectrum:

| Model | Configuration | Rationale |
|:---|:---|:---|
| **Logistic Regression** | L2-regularised, `class_weight="balanced"`, `max_iter=2000` | Inherently interpretable linear baseline; well-calibrated probabilities |
| **LightGBM** | 200 estimators, `class_weight="balanced"`, histogram-based splitting | State-of-the-art GBDT for tabular data; captures non-linear interactions |
| **TabNet** | Sequential attention, `max_epochs=100`, `lr=2e-2` | Deep learning architecture with learned feature-wise masks |

### 3. Evaluation Strategy

- **Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Holdout**: Single stratified 80/20 split (`random_state=42`) with fixed hyperparameters
- **Cross-Validation**: Stratified 5-fold CV with per-fold scaling (no leakage)
- **Explainability**: SHAP (global + local) and LIME (instance-level) for all three models
- **Fairness**: SHAP-based disaggregated analysis across gender (x2) and education (x3) subgroups

---

## Results

### Holdout Test Set (80/20 stratified split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.680 | 0.367 | **0.620** | 0.461 | 0.708 |
| LightGBM | 0.765 | 0.475 | 0.606 | **0.533** | **0.772** |
| TabNet | **0.820** | **0.665** | 0.371 | 0.476 | 0.759 |

**LightGBM achieves the best F1-Score (0.533) and ROC-AUC (0.772)**, making it the strongest overall model. TabNet achieves the highest accuracy (0.820) and precision (0.665) but at the cost of substantially lower recall (0.371), missing ~63% of actual defaults. Logistic Regression retains the highest recall (0.620) — critical in regulatory settings where missed defaults are costly.

### Baseline vs. SOTA Deltas (relative to Logistic Regression)

| Comparison | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| LightGBM vs. LR | +0.085 | +0.108 | −0.014 | +0.071 | +0.064 |
| TabNet vs. LR | +0.140 | +0.298 | −0.249 | +0.015 | +0.051 |

LightGBM improves over the linear baseline on every metric except recall (+0.064 ROC-AUC, +0.071 F1). TabNet gains +0.140 accuracy but loses −0.249 recall — a conservative decision boundary unsuitable as a sole predictor in regulatory contexts.

---

## Cross-Validation

Stratified 5-fold CV with per-fold `StandardScaler` fitting (no leakage). All 30,000 samples used; 5 folds, `random_state=42`.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.689 ± 0.007 | 0.380 ± 0.007 | 0.640 ± 0.018 | 0.476 ± 0.007 | 0.723 ± 0.008 |
| LightGBM | 0.763 ± 0.006 | 0.473 ± 0.010 | 0.615 ± 0.015 | 0.534 ± 0.011 | 0.776 ± 0.008 |
| TabNet | 0.820 ± 0.003 | 0.673 ± 0.020 | 0.359 ± 0.024 | 0.468 ± 0.017 | 0.773 ± 0.008 |

CV results confirm holdout findings with tight confidence bounds. LightGBM's low variance (F1 sigma = 0.011, AUC sigma = 0.008) indicates stable generalisation. TabNet shows the highest variance in precision (sigma = 0.020) and recall (sigma = 0.024), reflecting sensitivity to class distribution across folds.

---

## Explainability (SHAP + LIME)

### SHAP — Global Feature Importance

SHAP values were computed using model-appropriate explainers:

| Model | Explainer | Background Data |
|:---|:---|:---|
| Logistic Regression | `LinearExplainer` | Full training set |
| LightGBM | `TreeExplainer` | N/A (exact for trees) |
| TabNet | `KernelExplainer` | 50-sample from training set |

Background data sourced exclusively from the training set to prevent data leakage.

| Logistic Regression | LightGBM | TabNet |
|:---:|:---:|:---:|
| ![SHAP LR](outputs/shap/logistic_regression_summary.png) | ![SHAP LGBM](outputs/shap/lightgbm_summary.png) | ![SHAP TabNet](outputs/shap/tabnet_summary.png) |

### SHAP — Per-Feature Importance Ranking

| Rank | Logistic Regression | LightGBM | TabNet |
|:---:|:---|:---|:---|
| 1 | x6 (Repayment status) | x6 (Repayment status) | x6 (Repayment status) |
| 2 | x12 (Bill amount) | x7 (Repayment status) | x1 (Credit limit) |
| 3 | x1 (Credit limit) | x1 (Credit limit) | x18 (Payment amount) |

**Repayment status (x6) is the single most predictive feature** across all models — consistent with domain knowledge that recent payment behaviour is the strongest default signal. Spearman rank correlations between full SHAP rankings are moderate (rho = 0.29–0.33), indicating genuine model disagreement on lower-ranked features.

### SHAP — Local Explanation (Force Plot)

Per-instance force plots decompose a single prediction into feature contributions. Red bars push the prediction toward default; blue bars push toward non-default.

| Logistic Regression | LightGBM | TabNet |
|:---:|:---:|:---:|
| ![Force LR](outputs/shap/logistic_regression_force_idx0.png) | ![Force LGBM](outputs/shap/lightgbm_force_idx0.png) | ![Force TabNet](outputs/shap/tabnet_force_idx0.png) |

### LIME — Instance-Level Explanations

LIME provides local surrogate explanations with human-readable feature-contribution rules and threshold conditions (e.g., `x6 <= -0.87: -0.228`).

| Logistic Regression | LightGBM | TabNet |
|:---:|:---:|:---:|
| ![LIME LR](figures/lime_logistic_regression_0.png) | ![LIME LGBM](figures/lime_lightgbm_0.png) | ![LIME TabNet](figures/lime_tabnet_0.png) |

---

## Fairness Analysis

Two complementary fairness audits are performed: (1) a **performance-based audit** disaggregating Accuracy/Recall/F1 by demographic group, and (2) a **SHAP-based audit** decomposing feature-level bias across groups.

### Performance Disaggregation — Disparate Impact Ratios

The 80% rule (four-fifths rule) requires the selection rate of any unprivileged group to be at least 80% of the privileged group's rate. DIR < 0.80 flags a potential fairness violation.

#### Gender (x2: Female vs. Male)

| Model | DIR (Female / Male) | Passes 80% Rule |
|:---|:---:|:---|
| Logistic Regression | 0.706 | No |
| LightGBM | 0.843 | Yes |
| TabNet | 0.936 | Yes |

Logistic Regression assigns a substantially higher default rate to males (selection rate 0.453) than females (0.320), failing the 80% rule (DIR = 0.706). LightGBM and TabNet both pass.

#### Education (x3)

| Model | Group Pair | DIR | Passes 80% Rule |
|:---|:---|:---:|:---|
| LightGBM | Grad School / High School | 0.701 | No |
| LightGBM | University / High School | 0.941 | Yes |
| TabNet | Grad School / University | 0.655 | No |
| TabNet | High School / University | 1.000 | Yes |

Education-based disparities are present in all models. High School and University groups have higher selection rates than Grad School — likely reflecting genuine income/employment differences rather than model artefact, but meriting monitoring.

### SHAP-Based Fairness — Feature-Level Bias Decomposition

For each sensitive feature (x2 = gender, x3 = education), mean SHAP values are computed per demographic group. Features where the absolute SHAP gap between groups exceeds 0.02 are flagged:

- **DIRECT_BIAS**: The sensitive feature itself (x2 or x3) has a large SHAP gap, meaning the model directly uses demographics to shift predictions.
- **PROXY_BIAS**: A non-sensitive feature has a large SHAP gap, suggesting it acts as a proxy for demographics (e.g., credit limit correlating with education level).
- **OK**: Gap below threshold — no evidence of bias via that feature.

#### Gender (x2) — Female vs. Male

| Model | x2 Direct Bias (SHAP Gap) | Prediction Gap | Proxy Features Flagged |
|:---|:---:|:---:|:---|
| Logistic Regression | **+0.120** | +0.029 | x5 (Age, gap +0.025) |
| LightGBM | **+0.060** | +0.020 | x1 (Credit limit, gap +0.026) |
| TabNet | None (all < 0.02) | +0.002 | None |

Logistic Regression directly uses gender the most (x2 SHAP gap = 0.120), with males receiving +0.082 higher SHAP contribution from gender alone. TabNet is the most gender-fair model — no SHAP gap exceeds the threshold.

#### Education (x3)

| Model | x3 Direct Bias (SHAP Gap Range) | Top Proxy Features |
|:---|:---:|:---|
| Logistic Regression | 0.119 – 0.377 | x6 (+0.410), x12 (−0.238), x4 (+0.045), x5 (+0.053) |
| LightGBM | 0.028 – 0.793 | x6 (+0.305), x1 (+0.222), x19 (−0.127) |
| TabNet | 0.022 | x6 (+0.036), x1 (+0.027) |

Education bias is more pronounced across all models, with repayment status (x6) and credit limit (x1) acting as strong proxies. This reflects genuine correlation between education level and financial behaviour in the dataset.

### Fairness Visualisation

![SHAP Fairness — LightGBM x2](outputs/fairness/shap_fairness_lightgbm_x2.png)

*Grouped bar plot showing mean SHAP value per feature, split by gender (Female = blue, Male = orange) for LightGBM. A non-zero gap between bars indicates the model treats that feature differently across groups.*

---

## Key Insights

1. **Repayment status (x6) dominates all models** — it ranks first in mean |SHAP| across Logistic Regression, LightGBM, and TabNet, confirming that recent payment behaviour is the strongest default signal.
2. **LightGBM is the best overall model** — highest F1 (0.533) and ROC-AUC (0.772) on the holdout set, confirmed by 5-fold CV (F1 = 0.534 +/- 0.011).
3. **TabNet's high accuracy is misleading** — 0.820 accuracy masks a recall of only 0.371, missing ~63% of actual defaults. Unsuitable as sole model in regulatory contexts.
4. **Accuracy does not monotonically increase with complexity** — TabNet (deepest architecture) does not achieve the best ROC-AUC, confirming that well-tuned gradient boosting outperforms deep architectures for tabular credit data (Shwartz-Ziv & Armon, 2022).
5. **SHAP and LIME are concordant on top features** — both methods identify the same top features, cross-validating explanation robustness.
6. **TabNet is the most gender-fair model** — no SHAP feature gap exceeds 0.02 between male and female groups. Logistic Regression shows the strongest direct gender bias (x2 SHAP gap = 0.120).
7. **Education-based disparities are structural** — all models flag x3 with DIRECT_BIAS, with credit limit (x1) and repayment status (x6) acting as proxies. This likely reflects genuine socioeconomic patterns rather than model artefact.

---

## Interactive Demo

A Streamlit web application provides an interactive credit risk predictor:

- **Input**: 23 borrower features via structured sidebar (grouped into 4 expanders)
- **Output**: Approve/Reject decision, default probability, and SHAP feature-contribution bar chart
- **Model**: LightGBM (best overall)
- **Education section**: "How This Model Makes Decisions" explaining key features

```bash
pip install streamlit
streamlit run app.py
```

---

## Reproduction Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/xai-credit-risk.git
cd xai-credit-risk

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the complete pipeline
python main.py
```

This executes all pipeline stages sequentially:

| Step | Module | Output |
|:---:|:---|:---|
| 1 | `src/data_loader.py` | Dataset loading and exploratory plots |
| 2 | `src/preprocessor.py` | Scaled data, stratified split |
| 3 | `src/quick_train.py` | Trained models, `results/results.csv` |
| 4 | `src/cross_validation.py` | 5-fold CV on raw data, `results/cv_results.csv` |
| 5 | `src/model_comparison.py` | Baseline vs. SOTA chart and delta table |
| 6 | `src/shap_explainer.py` | SHAP summary/bar/force plots |
| 7 | `src/lime_explainer.py` | LIME instance-level explanations |
| 8 | `src/analysis.py` | Accuracy vs. interpretability analysis |
| 9 | `src/generate_images.py` | Publication-ready README plots |
| 10 | `src/fairness_audit.py` | Performance disaggregation, DIR ratios |
| 11 | `src/shap_fairness.py` | SHAP-based bias decomposition |

All outputs are written to:

| Directory | Contents |
|:---|:---|
| `models/` | Serialised trained models (`.pkl`) |
| `results/` | Evaluation metrics, CV results, SHAP/LIME/fairness reports (`.csv`, `.pkl`) |
| `outputs/shap/` | SHAP summary, bar, and force plots (9 PNGs, 300 DPI) |
| `outputs/fairness/` | Fairness heatmaps and SHAP fairness bar plots (8 PNGs, 300 DPI) |
| `outputs/images/` | Publication-ready comparison plots (3 PNGs) |
| `figures/` | LIME plots, accuracy vs. interpretability analysis |

---

## Project Structure

```
xai_credit_risk/
├── main.py                      # Pipeline orchestrator (12 sequential stages)
├── app.py                       # Streamlit interactive demo (LightGBM)
├── paper.md                     # Research paper (arXiv cs.LG style)
├── technical_report.md          # Full technical report
├── requirements.txt             # Python dependencies
├── src/
│   ├── __init__.py              # Package marker
│   ├── config.py                # Central constants (seeds, hyper-params, paths)
│   ├── utils.py                 # Shared helpers (predict, SHAP, data loading)
│   ├── data_loader.py           # UCI dataset loading via OpenML
│   ├── preprocessor.py          # StandardScaler, stratified split
│   ├── quick_train.py           # Model training and evaluation
│   ├── cross_validation.py      # Stratified 5-fold CV (raw data, per-fold scaling)
│   ├── shap_explainer.py        # SHAP global + local explanations
│   ├── lime_explainer.py        # LIME instance-level explanations
│   ├── model_comparison.py      # Baseline vs. SOTA comparison
│   ├── fairness_audit.py        # Performance disaggregation, DIR, 80% rule
│   ├── shap_fairness.py         # SHAP-based bias decomposition
│   ├── generate_images.py       # Publication-ready README plots
│   └── analysis.py              # Accuracy vs. interpretability analysis
├── outputs/
│   ├── shap/                    # SHAP plots (9 PNGs)
│   ├── fairness/                # Fairness heatmaps + SHAP fairness plots (8 PNGs)
│   └── images/                  # README-ready plots (3 PNGs)
├── data/                        # Preprocessed data artefacts
├── models/                      # Serialised trained models
├── results/                     # CSV metrics, CV results, fairness reports
└── figures/                     # LIME plots, analysis plots
```

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
