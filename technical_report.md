# Explainable AI (XAI) Framework for Credit Risk Prediction

## Technical Report

### Abstract

This project implements and evaluates Explainable AI (XAI) techniques for credit risk prediction. Three machine learning models — Logistic Regression, LightGBM, and TabNet — are trained on the UCI Credit Card Default dataset (30,000 samples, 23 features) and systematically explained using SHAP (global + local) and LIME (instance-level). Stratified 5-fold cross-validation confirms that LightGBM achieves the best overall performance (F1 = 0.534, ROC-AUC = 0.776), while TabNet attains the highest accuracy (0.820) at the cost of recall. SHAP analysis reveals that repayment status is the dominant predictive feature across all models, with moderate cross-model agreement (Spearman rho = 0.29-0.33). A dual fairness audit — combining disaggregated performance metrics with SHAP-based bias decomposition across gender and education subgroups — finds that TabNet is the most gender-fair model (no SHAP gap > 0.02) while Logistic Regression shows the strongest direct gender bias (x2 SHAP gap = 0.120). The results quantify the accuracy-interpretability trade-off and provide actionable guidance for deploying transparent ML systems in regulated financial services.

---

## 1. Introduction

Credit risk assessment is a critical financial application where model transparency is essential for regulatory compliance and customer trust. The EU AI Act classifies credit scoring as a high-risk AI system, requiring technical documentation and human oversight. GDPR Article 22 grants individuals the right to an explanation for automated decisions.

This project addresses these requirements by:

- Benchmarking three classifiers spanning the interpretability-performance spectrum
- Applying state-of-the-art XAI techniques (SHAP and LIME) to all models
- Quantifying accuracy vs. interpretability trade-offs with concrete metrics
- Validating results with stratified 5-fold cross-validation
- Auditing fairness across gender and education subgroups using both performance disaggregation and SHAP-based bias decomposition
- Providing an interactive Streamlit demo for stakeholder exploration

### Research Questions

1. How do linear, gradient-boosted, and deep learning models compare on credit risk prediction?
2. What are the key features driving credit risk predictions, and do models agree?
3. How do global (SHAP) and local (LIME) explanation methods complement each other?
4. What are the quantified trade-offs between model accuracy and interpretability?
5. Do models exhibit bias across demographic groups, and can SHAP decompose the source of that bias?

---

## 2. Dataset and Preprocessing

### Dataset

- **Source**: UCI Credit Card Default Dataset (30,000 samples, 23 features) via OpenML
- **Target**: Default payment next month (1 = default, 0 = no default)
- **Class Distribution**: 77.9% non-default, 22.1% default (imbalanced)
- **Features**: Credit limit (x1), demographics (x2-x5), repayment status (x6-x11), bill amounts (x12-x17), payment amounts (x18-x23)

### Data Preprocessing Pipeline

1. **Data Cleaning**: No missing values detected
2. **Feature Scaling**: `StandardScaler` fitted on training split only; test data is never seen during fitting
3. **Train-Test Split**: 80/20 stratified split (`random_state=42`), preserving class balance
4. **Class Balancing**: `class_weight="balanced"` applied to Logistic Regression and LightGBM; TabNet trained without explicit weighting
5. **Cross-Validation**: Per-fold `StandardScaler` fitting to prevent information leakage between folds

---

## 3. Methodology

### 3.1 Machine Learning Models

#### Logistic Regression
- **Type**: Linear model with L2 regularisation
- **Configuration**: `max_iter=2000`, `class_weight="balanced"`, `random_state=42`
- **Role**: Inherently interpretable baseline with well-calibrated probabilities

#### LightGBM
- **Type**: Gradient-boosted decision trees with histogram-based splitting
- **Configuration**: `n_estimators=200`, `class_weight="balanced"`, `random_state=42`, `verbose=-1`
- **Role**: State-of-the-art GBDT capturing non-linear interactions; expected to dominate on tabular data

#### TabNet
- **Type**: Deep learning architecture with sequential attention for tabular data
- **Configuration**: `seed=42`, `optimizer_params=dict(lr=2e-2)`, `max_epochs=100`, `batch_size=1024`, `virtual_batch_size=128`
- **Role**: Attention-based neural network with learned feature-wise masks; represents the deep learning approach

All hyperparameters are fixed (no tuning via validation) to ensure reproducibility.

### 3.2 Explainable AI Techniques

#### SHAP (SHapley Additive exPlanations)

Model-appropriate explainers are used:

| Model | SHAP Explainer | Background Data |
|:---|:---|:---|
| Logistic Regression | `LinearExplainer` | Full training set |
| LightGBM | `TreeExplainer` | N/A (exact for trees) |
| TabNet | `KernelExplainer` | 50-sample from training set |

Background data is sourced exclusively from the training set to prevent data leakage. Up to 200 test instances are sampled for global plots; 500 for fairness analysis.

**Outputs**: Summary (beeswarm) plots, bar plots (mean |SHAP|), and force plots (per-instance).

#### LIME (Local Interpretable Model-agnostic Explanations)

Local surrogate models for individual predictions with `num_samples=3000` per instance, generating human-readable feature-contribution rules with threshold conditions (e.g., `x6 <= -0.87: -0.228`).

### 3.3 Evaluation Metrics

**Performance**: Accuracy, Precision, Recall, F1-Score, ROC-AUC

**Interpretability**:
- SHAP feature consistency (1 - sigma(|SHAP|))
- LIME mean absolute contribution
- Model complexity (inverse proxy: LR = 1, LightGBM = 2, TabNet = 3)
- Overall interpretability = (0.6 x SHAP + 0.4 x LIME) / complexity

### 3.4 Cross-Validation Protocol

Stratified 5-fold CV on all 30,000 samples:
- Each fold fits a fresh `StandardScaler` on the training partition only
- All three models are trained and evaluated per fold
- Reports mean +/- std for all five metrics
- No data leaks between folds (scaling is per-fold)

### 3.5 Fairness Audit

Two complementary fairness analyses are performed:

**Performance disaggregation** (`src/fairness_audit.py`):
- Splits test predictions by demographic group (gender x2, education x3)
- Computes Accuracy, Precision, Recall, F1, ROC-AUC, and Selection Rate per subgroup
- Computes Disparate Impact Ratio (DIR) and applies the 80% rule: DIR < 0.80 flags a potential fairness violation

**SHAP-based bias decomposition** (`src/shap_fairness.py`):
- Computes mean SHAP values per feature, stratified by demographic group
- Measures the gap in mean SHAP between group pairs for every feature
- Flags features with absolute SHAP gap >= 0.02:
  - `DIRECT_BIAS`: The sensitive feature itself (x2 or x3) has a large SHAP gap, meaning the model directly uses demographics to shift predictions
  - `PROXY_BIAS`: A non-sensitive feature has a large SHAP gap, suggesting it acts as a proxy for demographics (e.g., credit limit correlating with education level)
  - `OK`: Gap below threshold; no evidence of bias via that feature

---

## 4. Results

### 4.1 Holdout Test Set Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.680 | 0.367 | **0.620** | 0.461 | 0.708 |
| LightGBM | 0.765 | 0.475 | 0.606 | **0.533** | **0.772** |
| TabNet | **0.820** | **0.665** | 0.371 | 0.476 | 0.759 |

**LightGBM** achieves the best F1-Score (0.533) and ROC-AUC (0.772), making it the strongest overall model. **TabNet** achieves the highest accuracy (0.820) and precision (0.665) but at the cost of substantially lower recall (0.371), missing ~63% of actual defaults. **Logistic Regression** retains the highest recall (0.620) — critical in regulatory settings where missed defaults are costly.

### 4.2 Stratified 5-Fold Cross-Validation

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.689 +/- 0.007 | 0.380 +/- 0.007 | 0.640 +/- 0.018 | 0.476 +/- 0.007 | 0.723 +/- 0.008 |
| LightGBM | 0.763 +/- 0.006 | 0.473 +/- 0.010 | 0.615 +/- 0.015 | 0.534 +/- 0.011 | 0.776 +/- 0.008 |
| TabNet | 0.820 +/- 0.003 | 0.673 +/- 0.020 | 0.359 +/- 0.024 | 0.468 +/- 0.017 | 0.773 +/- 0.008 |

CV results confirm holdout findings with tight confidence bounds. LightGBM's low variance (F1 sigma = 0.011, AUC sigma = 0.008) indicates stable generalisation across folds. TabNet shows the highest variance in precision (sigma = 0.020) and recall (sigma = 0.024), reflecting sensitivity to class distribution in each fold.

### 4.3 Baseline vs. SOTA Comparison

| Comparison | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| LightGBM vs. LR | +0.085 | +0.108 | -0.014 | +0.071 | +0.064 |
| TabNet vs. LR | +0.140 | +0.298 | -0.249 | +0.015 | +0.051 |

LightGBM improves over the linear baseline on every metric except recall (+0.064 ROC-AUC, +0.071 F1). TabNet gains +0.140 accuracy but loses -0.249 recall — a conservative decision boundary unsuitable as a sole predictor in regulatory contexts.

### 4.4 SHAP Explanations

#### Global Feature Importance

**Repayment status (x6)** is the single most predictive feature across all three models — consistent with domain knowledge that recent payment behaviour is the strongest default signal.

**Top features by model:**

| Rank | Logistic Regression | LightGBM | TabNet |
|:---:|:---|:---|:---|
| 1 | x6 (Repayment status) | x6 (Repayment status) | x6 (Repayment status) |
| 2 | x12 (Bill amount) | x7 (Repayment status) | x1 (Credit limit) |
| 3 | x1 (Credit limit) | x1 (Credit limit) | x18 (Payment amount) |

Cross-model agreement on the top feature is perfect, but Spearman rank correlations between full SHAP rankings are moderate (rho = 0.29-0.33), indicating genuine disagreement on lower-ranked features.

#### Model-Specific Insights

**Logistic Regression**: Concentrates importance heavily on x6 (38.2% of total |SHAP|) and x12 (25.9%). The linear model cannot capture interaction effects between credit utilisation and repayment delays; it relies on individually predictive features.

**LightGBM**: Distributes importance across repayment features (x6, x7), credit limit (x1), and payment amounts (x18, x20). The tree ensemble captures non-linear interactions between credit utilisation and repayment history that are invisible to the linear model.

**TabNet**: Attends to x6, x1, and payment features (x18, x23). The attention mechanism learns feature-wise masks that vary per instance, but the global ranking is broadly similar to LightGBM. TabNet's SHAP values (via KernelExplainer) are smaller in magnitude than LightGBM's (via exact TreeExplainer), reflecting the sampling approximation.

#### Local Explanation (Force Plots)

Per-instance force plots decompose a single prediction into feature contributions. For test instance 0 (predicted non-default):
- **Logistic Regression**: `x6 <= -0.87` contributes -0.228 (strongly pushes toward non-default)
- **LightGBM**: `x6 <= -0.87` contributes -0.031 (same direction, smaller magnitude)
- **TabNet**: Attention is more distributed across features with smaller individual magnitudes

### 4.5 LIME Explanations

LIME instance-level explanations are concordant with SHAP global importance: x6 and x1 consistently appear as top contributors across all models for the first three test instances.

LIME reveals model-specific feature thresholds, providing human-readable rules that complement SHAP's continuous attributions. This cross-method agreement strengthens the case for regulatory compliance.

### 4.6 Accuracy vs. Interpretability

| Model | SHAP Score | LIME Score | Complexity | Overall Interpretability |
|:---|:---:|:---:|:---:|:---|
| Logistic Regression | Highest | Moderate | 1.0 | Highest |
| LightGBM | Moderate | Moderate | 2.0 | Moderate |
| TabNet | Lowest | Moderate | 3.0 | Lowest |

The accuracy-interpretability trade-off is non-monotonic: TabNet (highest complexity) does not achieve the best discrimination (ROC-AUC), confirming that for tabular credit risk data, well-tuned gradient boosting outperforms deep architectures — consistent with Shwartz-Ziv & Armon (2022).

### 4.7 Fairness Analysis

#### Performance Disaggregation by Gender (x2)

| Model | Group | N | Accuracy | Recall | F1-Score | Selection Rate |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | Female | 3,598 | 0.715 | 0.582 | 0.465 | 0.320 |
| Logistic Regression | Male | 2,402 | 0.627 | 0.672 | 0.457 | 0.453 |
| LightGBM | Female | 3,598 | 0.781 | 0.602 | 0.539 | 0.262 |
| LightGBM | Male | 2,402 | 0.741 | 0.611 | 0.524 | 0.311 |
| TabNet | Female | 3,598 | 0.827 | 0.376 | 0.481 | 0.120 |
| TabNet | Male | 2,402 | 0.808 | 0.364 | 0.470 | 0.128 |

All models assign a higher selection rate (default prediction rate) to males than females. Logistic Regression shows the largest gender gap (0.453 vs. 0.320, DIR = 0.706), failing the 80% rule. LightGBM passes (DIR = 0.843) and TabNet is near parity (DIR = 0.936).

#### Disparate Impact Ratios (80% Rule)

| Model | Sensitive Feature | Privileged | Unprivileged | DIR | Passes |
|:---|:---|:---|:---|:---:|:---|
| Logistic Regression | x2 (Gender) | Male | Female | 0.706 | No |
| LightGBM | x2 (Gender) | Male | Female | 0.843 | Yes |
| TabNet | x2 (Gender) | Male | Female | 0.936 | Yes |
| Logistic Regression | x3 (Education) | University | Grad School | 0.730 | No |
| LightGBM | x3 (Education) | High School | Grad School | 0.701 | No |
| TabNet | x3 (Education) | University | Grad School | 0.655 | No |

Education-based disparities are present in all models. Grad School groups receive lower selection rates than University or High School groups — likely reflecting genuine income/employment correlations rather than model artefact, but meriting monitoring.

#### SHAP-Based Bias Decomposition — Gender (x2)

For each sensitive feature, mean SHAP values are computed per demographic group. Features where the absolute SHAP gap between groups exceeds 0.02 are flagged.

| Model | x2 Direct Bias (SHAP Gap) | Prediction Gap | Proxy Features |
|:---|:---:|:---:|:---|
| Logistic Regression | **+0.120** | +0.029 | x5 (Age, +0.025) |
| LightGBM | **+0.060** | +0.020 | x1 (Credit limit, +0.026) |
| TabNet | None (all < 0.02) | +0.002 | None |

Logistic Regression directly uses gender the most: the x2 SHAP gap of +0.120 means gender alone shifts predictions by 0.12 log-odds between females and males. TabNet is the most gender-fair model — no SHAP feature gap exceeds the 0.02 threshold.

#### SHAP-Based Bias Decomposition — Education (x3)

| Model | x3 Direct Bias (SHAP Gap Range) | Top Proxy Features |
|:---|:---:|:---|
| Logistic Regression | 0.119 - 0.377 | x6 (+0.410), x12 (-0.238), x1 (+0.099), x5 (+0.053) |
| LightGBM | 0.028 - 0.793 | x6 (+0.305), x1 (+0.222), x19 (-0.127), x14 (+0.110) |
| TabNet | 0.022 | x6 (+0.036), x1 (+0.027) |

Education bias is more pronounced across all models. Repayment status (x6) and credit limit (x1) act as strong proxies: different education levels have systematically different financial profiles, and the models pick up these differences. The "Other" education group (n = 82) shows extreme SHAP gaps (up to 0.793 for LightGBM), but the very small sample size makes this unreliable.

---

## 5. Discussion

### 5.1 Key Findings

1. **LightGBM is the recommended production model** — best F1 (0.533) and ROC-AUC (0.772) with low CV variance (F1 sigma = 0.011). Its non-linear decision boundary captures interactions that LR misses, without TabNet's recall penalty.

2. **Feature consensus exists at the top** — all models agree that repayment status (x6) is the most important feature, reinforcing domain knowledge. Disagreement on lower-ranked features (Spearman rho = 0.29-0.33) suggests genuine model specialisation.

3. **TabNet's high accuracy is misleading** — 0.820 accuracy masks a recall of only 0.371. In a credit default context, this means 63% of actual defaults are missed, which is unacceptable for regulatory use.

4. **Dual explanation methods provide robustness** — SHAP and LIME identify the same top features, cross-validating the interpretability claims. This redundancy strengthens the case for regulatory compliance.

5. **TabNet is the most gender-fair model** — no SHAP feature gap exceeds 0.02 between male and female groups (DIR = 0.936). Logistic Regression shows the strongest direct gender bias (x2 SHAP gap = 0.120, DIR = 0.706).

6. **Education-based disparities are structural** — all models flag x3 with DIRECT_BIAS, with credit limit (x1) and repayment status (x6) acting as proxies. This likely reflects genuine socioeconomic patterns in the dataset rather than model artefact.

### 5.2 Practical Implications

#### For Regulatory Compliance
- Logistic Regression with SHAP provides maximum transparency for audit trails
- SHAP force plots satisfy GDPR Article 22 requirements for individual explanations
- A tiered deployment — LightGBM as primary predictor with LR as regulatory fallback — balances performance and compliance

#### For Business Applications
- LightGBM offers the best balance of discrimination (AUC) and default detection (recall)
- LIME explanations enable customer service teams to communicate specific reasons for decisions
- Global SHAP importance guides risk management policy and feature engineering

#### For Ethical AI
- Class weighting mitigates but does not eliminate bias from the imbalanced dataset
- The SHAP-based fairness audit enables targeted bias mitigation: features flagged as PROXY_BIAS can be transformed or removed
- TabNet's attention mechanism implicitly reduces gender dependence, suggesting that architectural choices can contribute to fairness

### 5.3 Limitations

1. **Dataset specificity**: Results are based on a single Taiwanese credit card dataset (2005); generalisation to other populations requires validation
2. **Static analysis**: Temporal dynamics and concept drift are not modelled
3. **Hyperparameter tuning**: Fixed configurations were used; systematic tuning may alter rankings
4. **TabNet convergence**: TabNet's sensitivity to random seed and learning rate may affect reproducibility
5. **SHAP computational cost**: KernelExplainer for TabNet requires subsampling, introducing approximation error
6. **Small subgroup samples**: The "Other" education group (n = 82) produces unreliable fairness metrics; results for this subgroup should be interpreted with caution

---

## 6. Conclusions

### 6.1 Research Contributions

1. **Systematic benchmarking** of linear, gradient-boosted, and deep learning models with both holdout and 5-fold CV validation
2. **Dual explanation framework** applying SHAP and LIME to all three models with cross-method agreement analysis
3. **Quantified trade-offs** between accuracy, interpretability, and regulatory suitability
4. **Dual fairness audit** combining performance disaggregation (DIR, 80% rule) with SHAP-based feature-level bias decomposition
5. **Reproducible pipeline** from raw data to trained models, explanations, fairness reports, and an interactive demo — single-command execution

### 6.2 Recommendations

| Stakeholder | Recommendation |
|:---|:---|
| **Regulators** | Logistic Regression + SHAP for maximum transparency; TabNet for maximum gender fairness |
| **Risk Managers** | LightGBM for best overall discrimination and default detection |
| **Data Scientists** | Both SHAP and LIME for comprehensive explanation coverage; SHAP fairness for bias detection |
| **Customers** | LIME explanations for individual decision transparency |
| **Compliance Officers** | Monitor DIR < 0.80 flags; investigate PROXY_BIAS features for potential removal or transformation |

### 6.3 Future Work

1. **Counterfactual explanations**: "What-if" scenarios showing minimal feature changes to alter predictions
2. **Temporal analysis**: Study how explanations evolve with concept drift in credit markets
3. **User studies**: Evaluate explanation effectiveness with domain experts and affected individuals
4. **Hyperparameter optimisation**: Bayesian optimisation for all three models to ensure fair comparison
5. **Bias mitigation**: Test pre-processing (re-sampling), in-processing (fairness constraints), and post-processing (threshold adjustment) techniques on flagged subgroups

---

## 7. References

1. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
2. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD*.
3. Arik, S. O., & Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. *AAAI*.
4. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*.
5. Shwartz-Ziv, R., & Armon, A. (2022). Tabular Data: Deep Learning is Not All You Need. *Information Fusion*.
6. European Commission (2024). Regulation (EU) 2024/1689 — Artificial Intelligence Act.
7. European Parliament (2016). Regulation (EU) 2016/679 — General Data Protection Regulation, Article 22.
8. Yeh, I.-C. & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
9. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67.
10. Thomas, L. C. (2000). A survey of credit and behavioural scoring: forecasting financial risk of lending to consumers. *International Journal of Forecasting*, 16(2), 149-172.

---

## 8. Appendices

### A. Technical Implementation

- **Language**: Python 3.12
- **Libraries**: scikit-learn, lightgbm, pytorch-tabnet, shap, lime, streamlit, pandas, numpy, matplotlib, seaborn
- **Computation**: Standard laptop (Intel i7, 16 GB RAM); full pipeline completes in ~25 minutes (TabNet CV and SHAP KernelExplainer are the bottlenecks)
- **Pipeline entry**: `python main.py` executes all 12 stages sequentially

### B. Data Dictionary

| Feature | Description | Type |
|:---|:---|:---|
| x1 | Credit limit (NT$) | Numerical |
| x2 | Gender (1 = male, 2 = female) | Categorical |
| x3 | Education (1 = grad school, 2 = university, 3 = high school, 4+ = other) | Categorical |
| x4 | Marriage status (1 = married, 2 = single, 3 = other) | Categorical |
| x5 | Age (years) | Numerical |
| x6-x11 | Repayment status (-1 = pay duly, 1 = delay 1 month, ..., 9 = delay 9+ months) | Ordinal |
| x12-x17 | Bill statement amount (NT$, past 6 months) | Numerical |
| x18-x23 | Payment amount (NT$, past 6 months) | Numerical |

### C. Statistical Summary

- **Feature correlations**: Highest correlation between repayment status variables (x6-x11)
- **Missing values**: None detected
- **Outliers**: Retained; StandardScaler normalises magnitude without removing extreme values
- **Class balance**: Addressed via `class_weight="balanced"` (LR, LightGBM); TabNet trained without explicit weighting

### D. Pipeline Stages

| Step | Module | Output |
|:---:|:---|:---|
| 1 | `src/data_loader.py` | Dataset loading, exploratory plots |
| 2 | `src/preprocessor.py` | Scaled data, stratified 80/20 split |
| 3 | `src/quick_train.py` | Trained models, `results/results.csv` |
| 3b | `src/cross_validation.py` | 5-fold CV, `results/cv_results.csv` |
| 3c | `src/model_comparison.py` | Baseline vs. SOTA chart, delta table |
| 4 | `src/shap_explainer.py` | SHAP summary/bar/force plots |
| 5 | `src/lime_explainer.py` | LIME instance-level explanations |
| 6 | `src/analysis.py` | Accuracy vs. interpretability analysis |
| 6b | `src/generate_images.py` | Publication-ready README plots |
| 6c | `src/fairness_audit.py` | Performance disaggregation, DIR ratios |
| 6d | `src/shap_fairness.py` | SHAP-based bias decomposition |

---

*Report generated on April 11, 2026*
