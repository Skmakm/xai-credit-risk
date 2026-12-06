# Explainable AI for Credit Risk Prediction

[![CI](https://github.com/Skmakm/xai-credit-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/Skmakm/xai-credit-risk/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Status](https://img.shields.io/badge/Status-Deployed-green)
![ML](https://img.shields.io/badge/Machine%20Learning-XAI-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 🔗 Live

| | |
|:---|:---|
| **Scoring API** (Swagger UI) | **https://xai-credit-risk.onrender.com/docs** |
| **Interactive demo** | `https://huggingface.co/spaces/<your-hf-user>/xai-credit-risk` (set up per [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)) |
| **Model card** | [MODEL_CARD.md](MODEL_CARD.md) |
| **Interview guide** | [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) |

> Free tiers sleep when idle: the first request can take ~60 s. Open the links a minute before you present.

## 📊 Highlights

**Modelling & XAI**
- 3 ML models benchmarked: Logistic Regression, LightGBM, TabNet (holdout + stratified 5-fold CV)
- SHAP (global + local) and LIME explainability
- Fairness audit using Disparate Impact Ratio (DIR) + SHAP-based bias decomposition
- **Production model:** isotonic-calibrated LightGBM (Brier 0.170 → 0.138) with a **cost-optimal decision threshold** (0.14 for a 5:1 cost of missed default vs. wrongly declined customer)

**Production engineering**
- 113 pytest tests (+2 opt-in integration), 90% coverage, 80% gate (`make test`)
- FastAPI service, versioned `/v1` contract with **human-readable features**, batch scoring, SHAP **reason codes** and adverse-action reasons that exclude protected attributes
- Observability: JSON logs with request IDs, Prometheus `/metrics` (latency, decisions, score distribution), `/health` + `/ready` probes, optional API-key auth
- Self-contained Docker image (model baked in, non-root, pinned lock file, torch-free, ~256 MB RSS)
- CI/CD: lint → typecheck → test matrix → image build + container smoke test → push to GHCR → Render auto-deploys after checks pass; demo syncs to Hugging Face Spaces
- MLflow tracking + gated promotion, Pandera data contract, Evidently drift report, generated model card

A reproducible framework that benchmarks **Logistic Regression**, **LightGBM**, and **TabNet** on the UCI Credit Card Default dataset (30,000 clients, 22.1% default rate), applies **SHAP** and **LIME** explainability to all three architectures, and conducts a **dual fairness audit** — performance disaggregation and SHAP-based bias decomposition — across gender and education subgroups. The pipeline is validated with stratified 5-fold cross-validation (per-fold scaling, no leakage) and produces regulator-ready audit trails including force plots, disparate impact ratios, and feature-level bias flags. Every training run is tracked in MLflow, the served model passes an F1 promotion gate, and data drift is monitored with Evidently.

**Key result**: LightGBM achieves the best F1 (0.533) and ROC-AUC (0.772), but TabNet is the most gender-fair model (no SHAP bias flag) — demonstrating that accuracy and fairness do not always align.

---

## Architecture

```mermaid
flowchart LR
    subgraph research["Research pipeline (make train)"]
        A[OpenML data<br/>30k rows] --> B[Pandera contract]
        B --> C[LR / LightGBM / TabNet<br/>CV, SHAP, LIME, fairness]
        C --> F[(MLflow runs<br/>+ promotion gate)]
    end
    subgraph serving_train["Serving model (make train-serving)"]
        B --> S1[train / val / test split]
        S1 --> S2[LightGBM] --> S3[Isotonic calibration<br/>on validation]
        S3 --> S4[Cost-optimal threshold<br/>+ fairness check]
        S4 --> S5[(artifacts/serving_bundle.joblib<br/>metadata.json, MODEL_CARD.md)]
    end
    subgraph cicd["GitHub Actions"]
        S5 --> CI[lint, mypy, pytest 3.10/3.11<br/>artefact contract test]
        CI --> IMG[Docker build + container smoke test]
        IMG --> GHCR[(GHCR images)]
    end
    subgraph prod["Production"]
        IMG -- checks pass --> R["Render: FastAPI /v1/score /v1/explain<br/>/metrics /ready"]
        IMG -- CI success --> HF["HF Spaces: Streamlit demo"]
    end
    R -. score distribution, latency .-> M[Prometheus scrape]
    B -. reference vs. new data .-> D[Evidently drift report]
```

---

## Quickstart

```bash
git clone https://github.com/Skmakm/xai-credit-risk.git
cd xai-credit-risk
make install        # venv + pip install -e ".[dev]" (CPU torch wheel index)

make train          # research pipeline: data -> train -> CV -> SHAP/LIME -> fairness
make train-serving  # production bundle: calibrated model + threshold + MODEL_CARD.md
make test           # pytest + coverage gate (>= 80%)
make lint           # ruff check + format check
make typecheck      # mypy (src + api)

make api            # FastAPI at http://localhost:8000 (docs at /docs)
make demo           # Streamlit at http://localhost:8501
make drift          # Evidently drift report -> reports/drift_report.html
make docker         # docker compose up --build (api + demo)
make smoke URL=...  # smoke-test any running API (local or deployed)
```

The serving bundle (`artifacts/serving_bundle.joblib`, ~300 KB) is committed and versioned, so `make api` and `docker compose up` work straight after cloning. Retrain it with `make train-serving`; a contract test in CI guarantees the committed bundle loads and meets the quality floor.

---

## Table of Contents

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Scoring API](#scoring-api)
- [Methodology](#methodology)
- [Results](#results)
- [Cross-Validation](#cross-validation)
- [Explainability (SHAP + LIME)](#explainability-shap--lime)
- [Fairness Analysis](#fairness-analysis)
- [Key Insights](#key-insights)
- [Interactive Demo](#interactive-demo)
- [Experiment Tracking & Model Promotion](#experiment-tracking--model-promotion)
- [Deployment & Operations](#deployment--operations)
- [Interview Narrative](#interview-narrative)
- [Limitations](#limitations)
- [Reproduction Steps](#reproduction-steps)
- [Project Structure](#project-structure)
- [License](#license)

---

## Scoring API

The FastAPI service loads the serving bundle once at startup, runs a self-test on a reference applicant (startup fails if it doesn't pass), then serves requests. Every request is validated twice: pydantic checks types and ranges, and pandera enforces the dataset contract. Swagger UI: **`/docs`**.

| Endpoint | Method | Purpose |
|:---|:---:|:---|
| `/v1/score` | POST | Calibrated P(default), approve/reject at the cost-optimal threshold, risk band |
| `/v1/score/batch` | POST | Vectorised scoring of up to `MAX_BATCH_SIZE` applicants |
| `/v1/explain` | POST | Score + top-N SHAP reason codes + adverse-action reasons (protected attributes excluded) |
| `/v1/model-info` | GET | Version, threshold, cost ratio, test metrics, fairness, feature dictionary |
| `/health` · `/ready` | GET | Liveness · readiness (model loaded and self-test passed) |
| `/metrics` | GET | Prometheus: request count/latency per route, decisions, score histogram |
| `/predict` · `/explain` · `/model-info` | | Legacy `x1..x23` contract, kept for compatibility (deprecated) |

```bash
curl -s -X POST https://xai-credit-risk.onrender.com/v1/explain   # or http://localhost:8000 -H "Content-Type: application/json" -d '{
  "applicant": {
    "credit_limit": 50000, "sex": 1, "education": 2, "marital_status": 2, "age": 28,
    "repay_status_sep": 2, "repay_status_aug": 2, "repay_status_jul": 0,
    "repay_status_jun": 0, "repay_status_may": 0, "repay_status_apr": 0,
    "bill_amount_sep": 48000, "bill_amount_aug": 47000, "bill_amount_jul": 46000,
    "bill_amount_jun": 30000, "bill_amount_may": 20000, "bill_amount_apr": 10000,
    "paid_amount_sep": 0, "paid_amount_aug": 1000, "paid_amount_jul": 1500,
    "paid_amount_jun": 1000, "paid_amount_may": 1000, "paid_amount_apr": 1000
  },
  "top_n": 3
}'
```

```json
{
  "probability_of_default": 0.5818, "decision": "reject", "risk_band": "high", "threshold": 0.14,
  "model_version": "lightgbm-calibrated-9bdfecda", "request_id": "52e36275...",
  "reasons": [
    {"feature": "repay_status_sep", "label": "Repayment status (Sep)", "value": 2.0, "contribution": 2.02, "direction": "increases_risk"},
    {"feature": "repay_status_aug", "label": "Repayment status (Aug)", "value": 2.0, "contribution": 0.25, "direction": "increases_risk"},
    {"feature": "paid_amount_apr", "label": "Amount paid (Apr)", "value": 1000.0, "contribution": -0.16, "direction": "decreases_risk"}
  ],
  "adverse_action_reasons": ["Repayment status (Sep)", "Repayment status (Aug)", "Amount paid (Sep)", "Amount paid (Aug)"]
}
```

**Configuration** (environment variables): `API_KEY` (if set, scoring endpoints require `X-API-Key`), `LOG_LEVEL`, `MAX_BATCH_SIZE` (default 1000), `MODEL_BUNDLE_PATH`, `PORT`, `WEB_CONCURRENCY`.

### Production model: calibration and decision policy

The research benchmark picks the model, and `src/train_serving.py` turns it into a decision system (full detail in [MODEL_CARD.md](MODEL_CARD.md)):

| | Raw LightGBM @ 0.5 | Calibrated @ cost-optimal 0.14 |
|:---|---:|---:|
| ROC-AUC (ranking) | 0.765 | 0.764 |
| Brier (probability quality, lower is better) | 0.170 | **0.138** |
| Recall (defaults caught) | 0.596 | **0.747** |
| Expected cost / applicant (FN = 5, FP = 1) | 0.596 | **0.574** |

- **Why calibrate?** `class_weight="balanced"` inflates raw scores, so a "0.6" isn't a 60% default risk. Isotonic regression fitted on a separate validation split fixes this, and ranking (AUC) is unchanged.
- **Why 0.14?** With calibrated probabilities the Bayes-optimal cut-off is `C_FP / (C_FP + C_FN)` = 1/6 ≈ 0.17. The empirical search on validation data lands at 0.14. The cost ratio is a business input owned by credit risk and lives in `src/config.py`.
- **Fairness check:** at this threshold, approval rates pass the 80% rule for gender (DIR 0.95) but **fail it for education (DIR 0.59)**. This is reported, not hidden: see [Limitations](#limitations).

---

## Methodology

### 1. Data Preprocessing

| Step | Detail |
|:---|:---|
| **Dataset** | UCI Credit Card Default (30,000 instances, 23 features, CC BY 4.0), pinned as `data/raw/uci_credit_default.csv.gz` with a SHA-256 check (refresh from OpenML: `python -m src.data_loader --refresh-snapshot`) |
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
make demo        # http://localhost:8501
```

---

## Experiment Tracking & Model Promotion

Every training run is logged to a local MLflow file store (`mlruns/`): hyper-parameters from `src/config.py`, the five holdout metrics, the model artefact, and git-hash/seed/dataset-size tags.

```bash
make train                        # logs a run per training stage
make promote RUN_ID=<id>          # promote a run to models/production/
```

The promotion CLI enforces an **F1 >= 0.50 gate** — below-threshold runs are refused with a non-zero exit — and writes `models/production/promotion_metadata.json` recording the run ID, artefact path, and metrics. The API prefers the promoted artefact and reports its run ID in `/health` (`model_version: "mlflow:<run>"`), giving a full Staging → Production story.

Browse runs with `docker compose --profile tools up mlflow` (UI at :5000) or `mlflow ui --backend-store-uri mlruns/`.

---

## Deployment & Operations

### Containers

```bash
make docker                                  # api (:8000) + demo (:8501), model baked in
docker compose --profile tools up mlflow     # tracking UI (:5000), optional
docker run -p 8000:8000 ghcr.io/skmakm/xai-credit-risk-api:latest   # published image
```

The `Dockerfile` is multi-stage (`runtime` = API, the default last stage; `demo`; `mlflow`):
- serving dependencies are pinned in `requirements/serve.lock.txt` and contain no torch, MLflow or Streamlit;
- the calibrated bundle is baked in, so the image is self-contained and immutable per commit;
- it runs as a non-root user and binds to `$PORT`;
- it has a `HEALTHCHECK`, and `libgomp1` is installed for LightGBM.

### CI/CD

| Stage | What happens |
|:---|:---|
| `lint` · `typecheck` | ruff + mypy, in parallel |
| `test` | pytest on Python 3.10 / 3.11, 80% coverage gate, plus a contract test on the committed model bundle |
| `build` | builds the API and demo images, runs both containers, smoke-tests `/ready`, `/v1/explain`, `/metrics` and the demo |
| `publish` (main) | pushes `:latest` + `:<sha>` images to GHCR |
| `drift` (main) | Evidently report uploaded as an artefact |
| Render | `render.yaml` Blueprint, `autoDeployTrigger: checksPass`: deploys only after CI is green, gated by `/ready` health checks |
| HF Spaces | `deploy-hf-space.yml` syncs the Streamlit demo after CI succeeds on main |

Setup steps for Render, Hugging Face and GHCR: **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**.

### Monitoring

- **Service health:** Prometheus `http_requests_total` / `http_request_duration_seconds` per route template, so labels stay low-cardinality.
- **Model health:** `credit_decisions_total{decision}` and the `credit_default_probability` histogram. A shift in approval rate or score distribution is the earliest drift signal, available before any labels arrive.
- **Data drift:** `make drift` (Evidently) compares new data against the training reference.
- **Audit trail:** every decision is logged as JSON with `request_id`, model version, probability and decision. No raw applicant features are logged.

### Rollback

- **Bad deploy:** in Render, roll back to the previous deploy (one click). Images are immutable per git SHA in GHCR.
- **Bad model:** revert the commit that changed `artifacts/`. The bundle is versioned with the code, so `git revert` plus redeploy restores both together.
- **Research models:** `make promote RUN_ID=<previous-run>` re-promotes an earlier MLflow run.

### Limitations

- **Protected attributes.** `sex`, `education`, `marital_status` and `age` are model inputs, as in the original study. In a regulated lender they would be removed from the features, kept only for fairness monitoring, and the model retrained. They are already excluded from adverse-action reasons.
- **Education disparity.** Approval rates by education fail the 80% rule (DIR 0.59) at the cost-optimal threshold. Mitigations to discuss: drop the feature, group-aware thresholds (with legal review), or reweighing.
- **Old data.** The data is from Taiwan in 2005, so expect drift on any modern population.
- **Free-tier hosting.** Cold starts are about 60 s, there is a single instance, and there's no autoscaling.

### Future work

- MLflow server mode (Postgres + S3) with the model registry feeding the image build, instead of a committed bundle
- Scheduled drift jobs on logged production traffic, with alerting on drift share and approval-rate shift
- Shadow / canary deployments comparing a challenger model on live traffic
- Rate limiting and OAuth at an API gateway

---

## Interview Narrative

The full walkthrough, design trade-offs and 30 likely questions with answers are in **[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)**. The 30-second version:

> "I benchmarked three model families on 30k credit-card customers and explained them with SHAP and LIME. The most accurate model wasn't the fairest, so I built a dual fairness audit. Then I turned the winner into a decision system: calibrated probabilities, a threshold chosen from business costs rather than 0.5, and reason codes a loan officer could put in a decline letter. It runs as a FastAPI service with request tracing and Prometheus metrics. It ships as a self-contained Docker image through a CI pipeline that tests the code, the data contract and the model artefact before Render deploys it."

---

## Reproduction Steps

```bash
# 1. Clone the repository
git clone https://github.com/Skmakm/xai-credit-risk.git
cd xai-credit-risk

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies (pyproject.toml is the single source of truth)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

# 4. Run the complete pipeline
make train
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
xai-credit-risk/
├── main.py                      # Pipeline orchestrator (12 sequential stages)
├── app.py                       # Streamlit demo (uses the same serving bundle)
├── pyproject.toml               # Metadata, deps, ruff/mypy/pytest/coverage config
├── Dockerfile                   # Multi-stage: runtime (API) / demo / mlflow targets
├── docker-compose.yml           # api :8000, demo :8501, mlflow :5000 (tools profile)
├── render.yaml                  # Render Blueprint (API, deploys after CI passes)
├── MODEL_CARD.md                # Generated by src/train_serving.py
├── artifacts/                   # Committed serving bundle + metadata.json
├── requirements/serve.lock.txt  # Pinned serving deps for the image
├── deploy/huggingface/          # Space Dockerfile + README for the demo
├── scripts/smoke_test.sh        # Smoke-test any deployed API
├── docs/                        # INTERVIEW_GUIDE.md, DEPLOYMENT.md
├── api/                         # FastAPI scoring service
│   ├── main.py                  # App factory, /v1 routes, legacy routes, ops endpoints
│   ├── schemas.py               # Pydantic v2 contracts (legacy x1..x23 + v1 readable)
│   ├── features.py              # Readable name <-> model column mapping, protected attrs
│   ├── observability.py         # JSON logs, request IDs, Prometheus metrics
│   ├── settings.py              # Env-var configuration
│   └── dependencies.py          # Bundle loading (fallback: research artefacts)
├── tests/                       # 113 pytest tests (synthetic fixtures, stub models, API, bundle)
├── .github/workflows/           # ci.yml (lint..publish), deploy-hf-space.yml
├── src/
│   ├── __init__.py              # Package marker
│   ├── config.py                # Central constants (seeds, hyper-params, costs, paths)
│   ├── train_serving.py         # Calibrated bundle, cost threshold, fairness, model card
│   ├── schema.py                # Pandera dataset contract (+ serving-boundary variant)
│   ├── utils.py                 # Shared helpers (predict, SHAP, data loading)
│   ├── data_loader.py           # UCI dataset loading via OpenML (schema-validated)
│   ├── preprocessor.py          # StandardScaler, stratified split
│   ├── quick_train.py           # Model training, evaluation, MLflow logging
│   ├── mlflow_utils.py          # Run logging + gated promotion CLI (F1 >= 0.50)
│   ├── drift_report.py          # Evidently drift report (train vs. test)
│   ├── cross_validation.py      # Stratified 5-fold CV (raw data, per-fold scaling)
│   ├── shap_explainer.py        # SHAP global + local explanations
│   ├── lime_explainer.py        # LIME instance-level explanations
│   ├── model_comparison.py      # Baseline vs. SOTA comparison
│   ├── fairness_audit.py        # Performance disaggregation, DIR, 80% rule
│   ├── shap_fairness.py         # SHAP-based bias decomposition
│   ├── generate_images.py       # Publication-ready README plots
│   └── analysis.py              # Accuracy vs. interpretability analysis
├── mlruns/                      # MLflow file store (runs, metrics, artefacts)
├── models/production/           # Promoted artefact + promotion_metadata.json
├── outputs/
│   ├── shap/                    # SHAP plots (9 PNGs)
│   ├── fairness/                # Fairness heatmaps + SHAP fairness plots (8 PNGs)
│   └── images/                  # README-ready plots (3 PNGs)
├── data/                        # Preprocessed data artefacts
├── results/                     # CSV metrics, CV results, fairness reports
└── figures/                     # LIME plots, analysis plots
```

---

## License

This project is licensed under the **MIT License**. See [LICENSE](LICENSE) for details.
