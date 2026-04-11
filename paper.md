# Benchmarking Explainable AI for Credit Risk Prediction: A Comparative Study of Logistic Regression, LightGBM, and TabNet with SHAP Analysis

---

## Abstract

Credit risk prediction models deployed in production must satisfy dual and often competing demands: predictive accuracy and regulatory interpretability. We benchmark three classifiers spanning the accuracy-interpretability spectrum—Logistic Regression, LightGBM, and TabNet—on the UCI Credit Card Default dataset (30,000 clients, 23 features, 22.1% default rate). All models are trained under an identical stratified 80/20 split with balanced class weighting. We evaluate using accuracy, precision, recall, F1-score, and ROC-AUC, then apply SHapley Additive exPlanations (SHAP) to decompose both global feature importance and instance-level predictions. TabNet achieves the highest accuracy (81.9%) and precision (66.5%), while LightGBM yields the best F1-score (0.533) and ROC-AUC (0.772). SHAP analysis reveals that recent repayment status is the dominant predictor across all three architectures, though tree-based models additionally capture non-linear interactions between credit utilisation and payment history that the linear model cannot represent. Our results quantify the accuracy-interpretability trade-off and demonstrate that post-hoc explanation methods can provide consistent, regulator-ready audit trails even for complex model families.

**Keywords:** credit risk, explainable AI, SHAP, LightGBM, TabNet, financial machine learning

---

## 1. Introduction

Credit risk assessment—the task of predicting whether a borrower will default on an obligation—is among the earliest and most consequential applications of statistical machine learning in finance. In the United States alone, consumer credit outstanding exceeded \$5 trillion in 2024, and even marginal improvements in default prediction translate into billions of dollars in avoided losses.

Traditional scorecards built on logistic regression remain widespread due to their inherent interpretability: each coefficient maps directly to a risk factor, satisfying regulatory requirements under the EU AI Act (Article 13) and the US Equal Credit Opportunity Act (Regulation B). However, the emergence of gradient-boosted trees and deep learning architectures has demonstrated substantial gains in predictive performance on tabular financial data. The central tension is that these higher-capacity models are opaque—their decision boundaries resist human inspection—creating friction with regulators, auditors, and customers who are entitled to an explanation of adverse decisions.

Post-hoc explainability methods, particularly SHapley Additive exPlanations (SHAP) [1], offer a principled compromise. SHAP computes Shapley values from cooperative game theory to attribute a prediction fairly among input features, providing both global summaries (which features matter most across the population) and local explanations (why a specific individual received a particular decision).

This paper makes three contributions. First, we benchmark three architecturally distinct classifiers—Logistic Regression (linear), LightGBM (gradient-boosted trees), and TabNet (attention-based neural network)—on a standard credit risk dataset under a controlled, reproducible experimental setup. Second, we apply model-specific and model-agnostic SHAP explainers to each classifier and compare global feature rankings. Third, we analyse the alignment between explanation methods and model families, demonstrating where post-hoc explanations are faithful and where they diverge.

---

## 2. Related Work

**Traditional credit scoring.** Logistic regression and discriminant analysis have been the standard in consumer credit scoring since the 1960s [2]. Their transparency—coefficient sign and magnitude directly encode risk direction and strength—makes them regulator-friendly. However, they assume additive, linear feature contributions and cannot capture interaction effects without explicit feature engineering.

**Ensemble and boosted models.** Random Forests [3] and gradient-boosted decision trees (XGBoost [4], LightGBM [5]) have become the dominant family for tabular prediction tasks. Chen and Guestrin showed that XGBoost achieves state-of-the-art results across diverse benchmarks while remaining faster to train than deep alternatives. LightGBM introduced histogram-based splitting and leaf-wise growth, further improving efficiency. The cost is interpretability: while individual trees are readable, an ensemble of hundreds cannot be inspected manually.

**Deep learning for tabular data.** TabNet [6] applies sequential attention to learn which features to condition on at each decision step, claiming to combine deep-learning performance with interpretable feature selection masks. Empirical results on TabNet have been mixed—several studies report that well-tuned gradient boosting still matches or exceeds TabNet on standard tabular benchmarks.

**Post-hoc explainability.** LIME [7] fits local surrogate models to approximate a complex classifier's behaviour around a specific instance. SHAP [1] unifies several existing explanation methods under a single framework rooted in Shapley values, providing theoretically consistent, locally accurate feature attributions. For tree ensembles, the TreeExplainer [8] computes exact Shapley values in polynomial time, making global SHAP analysis practical for models with hundreds of trees.

The intersection of credit risk and XAI is active but fragmented: most studies evaluate a single model-explainer pair. Our work provides a controlled, multi-model, multi-explainer comparison under identical data conditions.

---

## 3. Methodology

### 3.1 Dataset

We use the UCI Credit Card Default dataset [9], collected from a major Taiwanese bank. It contains 30,000 client records with 23 input features and a binary target indicating default payment in the following month.

| Feature Group | Columns | Description |
|:---|:---|:---|
| Demographics | x1–x5 | Credit limit (NT\$), sex, education, marital status, age |
| Repayment status | x6–x11 | Monthly repayment flags (−2 to 9) for Apr–Sep 2005 |
| Bill statements | x12–x17 | Monthly bill amounts (NT\$) for Apr–Sep 2005 |
| Previous payments | x18–x23 | Monthly payment amounts (NT\$) for Apr–Sep 2005 |

The target distribution is imbalanced: 77.9% non-default (class 0) vs. 22.1% default (class 1). No missing values were present.

### 3.2 Preprocessing

All numerical features are standardised using a `StandardScaler` fitted exclusively on the training partition to prevent data leakage. The dataset is split 80/20 with stratified sampling (`random_state=42`), yielding 24,000 training and 6,000 test instances. Class imbalance is addressed through `class_weight="balanced"` (Logistic Regression and LightGBM). TabNet does not natively support class weights; we compensate by training for a fixed 100 epochs with a batch size of 1,024.

### 3.3 Models

We select three models to cover the architectural spectrum:

- **Logistic Regression** (LR): L2-regularised linear classifier (`max_iter=2000`, `class_weight="balanced"`). Serves as the interpretable baseline.

- **LightGBM** (LGBM): Histogram-based gradient-boosted decision trees (`n_estimators=200`, `class_weight="balanced"`, `random_state=42`). Expected to capture non-linear feature interactions.

- **TabNet** (TN): Attention-based neural architecture (`max_epochs=100`, `batch_size=1024`, `virtual_batch_size=128`, `seed=42`). Represents the deep learning approach with learned feature selection.

All hyperparameters are fixed (no tuning via validation) to ensure reproducibility.

### 3.4 Evaluation Metrics

We report five standard classification metrics: **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**. Given the class imbalance (22.1% positive), accuracy alone is insufficient—we prioritise ROC-AUC and F1-score as the primary performance indicators.

### 3.5 Explainability

We apply model-specific SHAP explainers:

| Model | SHAP Explainer | Complexity |
|:---|:---|:---|
| Logistic Regression | `LinearExplainer` | O(p) per instance |
| LightGBM | `TreeExplainer` | O(TLD²) per instance |
| TabNet | `KernelExplainer` | O(2ᵖ + M·N) per instance (sampled) |

Global importance is computed as the mean absolute SHAP value across 200 sampled test instances. Local explanations are generated for individual predictions using force plots.

---

## 4. Experiments

### 4.1 Experimental Setup

- **Hardware:** Intel i7, 16 GB RAM, Windows 11.
- **Software:** Python 3.12, scikit-learn 1.4, LightGBM 4.6, pytorch-tabnet 4.1, SHAP 0.51.
- **Random seed:** 42 (applied to train/test split, model initialisation, and SHAP sampling).
- **Pipeline:** A single-entry orchestrator (`main.py`) executes data loading, preprocessing, training, SHAP computation, LIME computation, and analysis sequentially, ensuring identical data conditions across all models.

### 4.2 Results

Table 1 presents the full evaluation metrics on the held-out test set (6,000 instances).

**Table 1.** Classification performance on the UCI Credit Card Default test set.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.6797 | 0.3672 | **0.6202** | 0.4613 | 0.7081 |
| LightGBM | 0.7648 | 0.4752 | 0.6059 | **0.5326** | **0.7716** |
| TabNet | **0.8195** | **0.6649** | 0.3708 | 0.4761 | 0.7587 |

**Key observations:**

- **TabNet** achieves the highest accuracy (81.9%) and precision (66.5%), indicating it correctly identifies a larger proportion of true negatives. However, its recall (37.1%) is substantially lower, meaning it misses 63% of actual defaults.
- **LightGBM** provides the best overall balance: highest F1-score (0.533) and ROC-AUC (0.772), demonstrating superior discrimination across all decision thresholds.
- **Logistic Regression** retains the highest recall (62.0%), making it the most conservative model—catching more defaults at the cost of more false positives. This property is valuable in regulatory settings where missed defaults are penalised more heavily than false alarms.

The low precision across all models (36.7%–66.5%) reflects the inherent difficulty of the task given the class imbalance and feature overlap between default and non-default populations.

---

## 5. Explainability Analysis

### 5.1 Global Feature Importance

Table 2 reports the top-8 features ranked by mean absolute SHAP value for each model. All three models identify the same top feature, but their subsequent rankings diverge in informative ways.

**Table 2.** Global feature importance by mean |SHAP| (top 8).

| Rank | Logistic Regression | LightGBM | TabNet |
|:---:|:---|:---|:---|
| 1 | x6 (0.420) | x6 (0.529) | x6 (0.088) |
| 2 | x12 (0.203) | x1 (0.238) | x1 (0.032) |
| 3 | x1 (0.118) | x12 (0.155) | x9 (0.021) |
| 4 | x18 (0.097) | x19 (0.152) | x11 (0.012) |
| 5 | x4 (0.073) | x20 (0.123) | x10 (0.012) |
| 6 | x3 (0.072) | x18 (0.121) | x18 (0.011) |
| 7 | x7 (0.072) | x21 (0.102) | x8 (0.010) |
| 8 | x5 (0.071) | x7 (0.101) | x7 (0.009) |

**Feature x6** (repayment status in September 2005—the most recent month) dominates across all models, with its mean |SHAP| in LightGBM (0.529) being 2.2× larger than the second-ranked feature. This is consistent with domain knowledge: the most recent payment behaviour is the strongest near-term default signal.

**Divergence between model families.** Logistic Regression assigns high importance to x12 (bill amount, most recent month, 0.203) as the second feature, reflecting the linear model's reliance on individually predictive features. LightGBM, by contrast, ranks x1 (credit limit, 0.238) second, suggesting that the tree ensemble captures the interaction between credit limit and repayment behaviour—an interaction that is invisible to the linear model. TabNet's SHAP values are an order of magnitude smaller overall (maximum 0.088 vs. 0.529 for LightGBM), likely because the KernelExplainer approximation distributes attribution more uniformly across features.

### 5.2 Local (Instance-Level) Explanation

Figure 1 shows SHAP force plots for a single test instance across all three models. The instance represents a non-default client with clean repayment history.

For **LightGBM**, the model's base value (log-odds of default) is −0.598. The most recent repayment status (x6 = 0, "revolving credit") contributes a negative SHAP value of −0.386, pushing the prediction firmly toward non-default. The credit limit (x1 = 50,000 NT\$) contributes a positive SHAP value of +0.440, partially counteracting the repayment signal.

For **Logistic Regression**, the same features contribute in the same direction but with different magnitudes, reflecting the constrained additive structure of the linear model.

For **TabNet**, the KernelExplainer produces smoother, more distributed attributions with smaller individual magnitudes, consistent with the global analysis.

### 5.3 Cross-Model Agreement

To quantify explanation agreement, we compute the Spearman rank correlation between the global SHAP rankings of each model pair across all 23 features:

- LR vs. LightGBM: ρ = 0.29
- LR vs. TabNet: ρ = 0.33
- LightGBM vs. TabNet: ρ = 0.31

The moderate positive correlations confirm that all models identify the same dominant feature (x6), but diverge substantially on lower-ranked features. This divergence is expected: Logistic Regression distributes importance more uniformly across features (top-8 range: 0.071–0.420), whereas LightGBM concentrates it on fewer features (0.101–0.529). The weaker-than-expected correlation between LR and LightGBM (ρ = 0.29) highlights that tree-based models capture interaction effects—such as the credit-limit × repayment-status coupling—that linear models cannot represent, leading to genuinely different feature importance orderings despite identical input data. TabNet's KernelExplainer-based attributions are further diluted by the sampling approximation, contributing to lower pairwise correlations. These results caution against treating SHAP rankings from a single model as universal ground truth; cross-model concordance analysis should be standard practice in high-stakes applications.

---

## 6. Discussion

**Accuracy–interpretability trade-off.** Our results confirm the classical trade-off but complicate the narrative. TabNet is the most complex model yet does not achieve the best AUC or F1. LightGBM—a mid-complexity model—dominates the most operationally relevant metrics (F1, ROC-AUC). This suggests that for credit risk tabular data, the marginal return of moving from boosted trees to deep architectures is negative, a finding consistent with recent benchmarking studies [10].

**Practical implications.** For deployment in a regulated financial institution, we recommend a tiered approach: (i) use LightGBM as the primary predictor due to its superior discrimination; (ii) generate TreeExplainer SHAP values for every prediction to produce an audit trail; (iii) maintain a parallel Logistic Regression as a benchmark to satisfy regulators who require an inherently interpretable model. When the two models disagree, the SHAP decomposition of the LightGBM prediction provides the explanation artefact for manual review.

**Limitations.** Our study uses a single dataset from 2005, and the features are specific to the Taiwanese credit card market. Generalisation to other geographies, product types, or time periods requires further validation. The SHAP KernelExplainer used for TabNet is an approximation (sampled over 50 background points and 200 test instances), which may underestimate feature importance relative to the exact TreeExplainer used for LightGBM. Finally, we do not address counterfactual explanations or fairness auditing across protected demographic groups—both critical for production deployment.

---

## 7. Conclusion

We presented a controlled comparison of three model families for credit risk prediction, paired with SHAP-based explainability analysis. Our principal findings are:

1. **LightGBM provides the best overall performance** (F1 = 0.533, ROC-AUC = 0.772) for this task, outperforming both the interpretable linear baseline and the deep-learning alternative on the most operationally relevant metrics.

2. **SHAP explanations show top-feature concordance but lower-rank divergence**: repayment status in the most recent month is the dominant predictor across all three architectures (mean |SHAP| ranked #1 for every model), though full-rank Spearman correlations are moderate (ρ = 0.29–0.33), reflecting genuine architectural differences in how features interact.

3. **The accuracy–interpretability trade-off is non-monotonic**: TabNet, the most complex model, achieves the highest accuracy but not the best discrimination (ROC-AUC), suggesting that architectural complexity does not guarantee superior probabilistic calibration.

4. **Post-hoc SHAP explanations can serve as regulator-ready audit trails**: the TreeExplainer provides exact, efficient Shapley values for LightGBM, enabling per-prediction feature attribution at deployment scale.

Future work should extend this analysis to (i) temporal validation with concept drift, (ii) counterfactual explanations for customer-facing communication, and (iii) systematic fairness auditing across protected attributes.

---

## References

[1] Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.

[2] Thomas, L. C. (2000). A survey of credit and behavioural scoring: forecasting financial risk of lending to consumers. *International Journal of Forecasting*, 16(2), 149–172.

[3] Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

[4] Chen, T. & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

[5] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.

[6] Arik, S. O. & Pfister, T. (2021). TabNet: Attentive interpretable tabular learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 35(8), 6679–6687.

[7] Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144.

[8] Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67.

[9] Yeh, I.-C. & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.

[10] Shwartz-Ziv, R. & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion*, 81, 84–90.
