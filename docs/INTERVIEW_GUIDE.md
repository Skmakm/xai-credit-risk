# Interview guide: XAI Credit Risk

How to present this project, what to show, and how to answer the questions interviewers actually ask. Every number here comes from this repository (`results/`, `artifacts/metadata.json`, `MODEL_CARD.md`). Re-check them if you retrain.

---

## 1. The pitch

**30 seconds**

> "I built an explainable credit-default scoring system on 30,000 real credit-card customers. I benchmarked logistic regression, LightGBM and TabNet. LightGBM won on F1 and AUC, but the fairness audit showed the most accurate model isn't the fairest. I then productionised the winner: calibrated probabilities, a decision threshold set by business cost rather than 0.5, and SHAP reason codes for decline letters. It's served by FastAPI with tracing and Prometheus metrics, packaged as a self-contained Docker image, and deployed through CI that tests the code, the data contract and the model artefact before release."

**2 minutes:** walk the architecture diagram in the README from left to right. Cover these points:
1. **Problem:** predict next-month default, and explain every decision, because credit is a regulated domain (GDPR Art. 22, ECOA/Reg B, RBI fair-practice norms).
2. **Research:** 3 models, holdout + 5-fold CV, SHAP + LIME, two fairness audits.
3. **Decision system:** calibration, cost-based threshold, fairness at the operating point.
4. **Engineering:** contract-validated API, observability, CI/CD, immutable images, rollback.
5. **Honest limitation:** education disparity fails the 80% rule, and what you would do about it.

## 2. Live demo script (5 minutes)

Open the links a minute early, because free tiers sleep.

1. **Swagger `/docs`**: `GET /v1/model-info` shows the threshold 0.14, the cost ratio 5, metrics and fairness.
2. `POST /v1/explain` with the example applicant → **approve**, low risk.
3. Change `repay_status_sep` and `repay_status_aug` to `2` → **reject**. Show that `reasons` puts repayment status first, and that `adverse_action_reasons` lists **no protected attributes**.
4. Send `"sex": 3` → **422**. Point out that input is validated at the boundary by pydantic and pandera.
5. `GET /metrics` shows `credit_decisions_total` and the score histogram. "This is how I'd catch drift before labels arrive."
6. Switch to the **HF Space**: same model, same threshold, plus a SHAP chart for non-technical stakeholders.
7. Switch to **GitHub Actions**: a green pipeline, with the container smoke test as the last gate.

## 3. Numbers to know cold

| Fact | Value |
|:---|:---|
| Dataset | UCI Default of Credit Card Clients, 30,000 rows, 23 features, 22.1% default |
| Best research model | LightGBM: F1 0.533, ROC-AUC 0.772 holdout; CV F1 0.534 ± 0.011 |
| TabNet trap | accuracy 0.820 but recall 0.371 (misses ~63% of defaults) |
| Calibration | Brier 0.170 → **0.138**, AUC unchanged (0.765 → 0.764) |
| Threshold | **0.14** for FN:FP cost 5:1 (theory: 1/6 ≈ 0.167) |
| Recall at policy | 0.596 → **0.747** |
| Expected cost / applicant | 0.596 → 0.574 (≈4% lower) |
| Fairness at policy | gender DIR **0.95** (pass), education DIR **0.59** (fail) |
| Top driver | most recent repayment status (`x6` / `repay_status_sep`) in every model |
| Tests | 113 (+2 opt-in integration), 90% coverage, 80% CI gate |
| API latency | ~12 ms for score + SHAP on a laptop; ~256 MB RSS |

## 4. Design decisions and trade-offs

| Decision | Why | Trade-off / alternative |
|:---|:---|:---|
| LightGBM for serving | Best F1/AUC, exact fast TreeSHAP, small artefact, no torch | TabNet fairer on gender but poor recall, needs torch |
| Isotonic calibration on a separate validation split | Balanced class weights distort probabilities; isotonic is non-parametric | Platt scaling is smoother with little data; isotonic can overfit small sets |
| Threshold from costs, not 0.5 | 0.5 is arbitrary; lenders care about expected loss | Cost ratio is an assumption owned by the business, so it lives in config |
| SHAP on the uncalibrated model | TreeSHAP is exact on trees; isotonic is monotonic, so ranking and sign are preserved | Contributions are in log-odds, not calibrated probability, and this is documented |
| Committed model bundle (300 KB) | Image is self-contained and reproducible; `git revert` rolls back model and code together | At scale you'd pull from a registry (MLflow/S3) at build time |
| `/v1` + deprecated legacy routes | Readable contract without breaking existing clients | Two contracts to maintain until legacy removal |
| Pydantic **and** pandera | Pydantic gives per-field types and errors; pandera gives the same contract as training data | Ranges are duplicated in two places, both covered by tests |
| Route-template metric labels | Bounded Prometheus cardinality | Less per-URL detail |
| Serving deps split from training | Smaller image, smaller attack surface, faster cold start | Need `.[train,demo]` for dev/CI |
| Render + HF free tiers | Zero cost, real HTTPS URLs, CI-gated deploys | Cold starts, single instance; Cloud Run/ECS for real traffic |

## 5. Likely questions with strong answers

### Modelling

**Q1. Why not just use accuracy?**
22% of customers default, so "approve everyone" scores 78% accuracy. TabNet shows the trap: the best accuracy (0.82), but it misses 63% of defaulters. I report F1, recall and AUC, and the production decision is driven by expected cost.

**Q2. How did you handle class imbalance?**
In training I used `class_weight="balanced"`. That distorts probabilities, so I recalibrate on held-out validation data. Then I don't need resampling such as SMOTE, which can create unrealistic synthetic borrowers.

**Q3. How did you avoid data leakage?**
- The scaler is fitted on the training split only.
- CV refits the scaler inside each fold.
- Calibration and threshold use a validation split that's separate from the test set, so test metrics are untouched.
- SHAP background data comes from training data only.

**Q4. Why is the threshold 0.14 and not 0.5?**
I assumed a missed default costs 5× a wrongly declined customer. With calibrated probabilities the Bayes-optimal cut-off is `C_FP/(C_FP+C_FN)` = 1/6. The empirical search on validation data gave 0.14. If the business changes the ratio, it's a config change plus a retrain, and the model card regenerates.

**Q5. What does calibration change, and how do you know it worked?**
It doesn't change ranking (AUC stays 0.765/0.764). It makes the numbers mean what they say. The Brier score dropped from 0.170 to 0.138. You need that for expected-loss pricing (PD × LGD × EAD) and for a meaningful threshold.

**Q6. Why LightGBM over deep learning?**
On tabular data, tuned GBDTs usually match or beat deep nets (Shwartz-Ziv & Armon 2022), and my results agree: TabNet had lower AUC and far lower recall. LightGBM also gives exact SHAP in milliseconds and a 300 KB artefact.

**Q7. How would you improve the model?**
- Feature engineering: utilisation (bill/limit), payment ratio (paid/bill), delinquency trend.
- Hyperparameter search with Optuna, tracked in MLflow.
- Monotonic constraints (more delay can never lower risk), which regulators like.
- Then compare against the current model in shadow mode before switching.

### Explainability and fairness

**Q8. SHAP vs LIME, and why both?**
SHAP has game-theoretic guarantees (additivity, consistency) and is exact and fast for trees. LIME fits a local linear surrogate, which is model-agnostic but unstable across runs. Using both cross-checks the explanations; they agree on the top drivers.

**Q9. What are adverse-action reasons, and why exclude protected attributes?**
When a lender declines credit it must state the principal reasons (US ECOA/Reg B, and similar rules elsewhere). I take the top risk-increasing SHAP features and never cite sex, age, marital status or education. A lender can't legally say "declined because of your age".

**Q10. Your model fails the 80% rule on education. Isn't that a problem?**
Yes, and I report it rather than hide it. At the cost-optimal threshold, approval rates range from 48% (high school) to 80% for the small "Other" group (63% for graduate school), giving a DIR of 0.59. Part of that gap comes from a small group, which is itself a finding: report group sizes and confidence intervals with any fairness metric. My options are:
- remove education (and the other protected attributes) from the features and retrain;
- check proxies; the SHAP audit shows credit limit and repayment status carry education signal;
- consider reweighing or constrained training (e.g. Fairlearn).
Group-specific thresholds would need legal review, because they can amount to disparate treatment. The choice is a business and legal decision; my job is to measure it and present the trade-off.

**Q11. If you remove protected attributes, is the model fair?**
Not necessarily: proxies remain. That's why the SHAP-based audit looks for features whose contributions differ by group (proxy bias), not just the protected column itself.

### Engineering and MLOps

**Q12. Walk me through a request.**
1. The middleware assigns or propagates `X-Request-ID`.
2. Pydantic validates types and ranges, and readable names are mapped to model columns.
3. Pandera validates the same contract as the training data.
4. The data is scaled, LightGBM produces a raw score, and the isotonic calibrator converts it.
5. The threshold produces a decision and risk band; `/explain` also runs TreeSHAP.
6. The middleware records Prometheus metrics and writes a JSON log line.
Total time is about 12 ms.

**Q13. How do you know the model still works in production?**
There are three layers.
- **Service:** latency, error rate and `/ready`.
- **Model output:** the approval rate and score histogram from `/metrics`. These move first, before labels arrive.
- **Data:** Evidently drift reports comparing incoming features with the training reference.
When labels arrive (30+ days later), compute realised AUC and calibration and compare against the model card. Each alert has a runbook: investigate, retrain, shadow-test, promote.

**Q14. How do you deploy safely and roll back?**
- CI gates lint, types, 113 tests and a contract test on the committed model bundle, then boots the real container and smoke-tests it.
- Render deploys only when checks pass, and `/ready` gates traffic.
- Images are immutable per git SHA in GHCR.
- Rollback is one click in Render, or `git revert`; because the model ships with the code, model and code roll back together.

**Q15. Why commit the model to git? Isn't that bad practice?**
For a 300 KB artefact it's a deliberate simplicity choice: reproducible images and atomic rollback. At larger scale I'd store models in a registry (MLflow plus S3), have CI pull a pinned model version at image build time, and keep the same contract test. The repo already has MLflow tracking and a gated promotion CLI as the starting point.

**Q16. How would this scale to 1,000 requests per second?**
Scoring is CPU-bound and stateless, so it scales horizontally. In order:
- multiple uvicorn workers (`WEB_CONCURRENCY`) behind a load balancer, with autoscaling on CPU or p95 latency (Cloud Run, ECS, Kubernetes HPA);
- the batch endpoint for bulk jobs;
- SHAP only when needed (`/score` vs `/explain`);
- for very high throughput, export to ONNX or Treelite.

**Q17. How do you test ML code?**
- Synthetic, seeded fixtures that satisfy the data contract, so tests run without network access.
- Tiny models trained in milliseconds.
- Property tests, e.g. a higher false-negative cost must lower the threshold, and the threshold recovers the Bayes-optimal 1/6 on perfectly calibrated data.
- API tests with a stub model.
- A contract test on the real committed artefact (it unpickles, matches its metadata, AUC ≥ 0.75, calibration doesn't worsen Brier).
- An opt-in end-to-end integration run.

**Q18. Tell me about a bug you found.**
The first bundle was pickled from `python -m src.train_serving`, so its class was recorded as `__main__.ServingBundle` and the API couldn't unpickle it. Unit tests passed, because they pickle inside pytest. Only the live smoke test caught it. I fixed it by re-importing under the package name and added a contract test asserting the shipped artefact's class module. Second bug: LightGBM needs `libgomp1`, which slim Python images lack, so the container would crash at import. Now it's installed explicitly and the CI container smoke test covers it. Third, after go-live, OpenML started returning 404 for the dataset file, which broke the drift job and would block retraining on any fresh machine. I pinned a byte-reproducible, SHA-256-verified snapshot in the repo, so the loader refuses silently changed data. I also made the drift job a non-blocking monitoring step, so an external outage can't stop a release.

**Q19. Security?**
- Optional API key, compared in constant time.
- Strict input schemas (`extra="forbid"`) and bounded batch size (413).
- Non-root container, pinned dependencies and a minimal serving dependency set.
- No raw applicant data in logs.
- For a real deployment I'd add OAuth/mTLS at a gateway, rate limiting, and dependency scanning (pip-audit, Trivy) in CI.

**Q20. What would you do with more time?**
- A model registry feeding the build, and shadow/canary deployment of a challenger model.
- Scheduled drift jobs with alerting.
- Removing protected attributes and re-running the fairness trade-off.
- Monotonic constraints, and Optuna tuning tracked in MLflow.

### Behavioural

**Q21. What was the hardest part?**
Choosing between "best model" and "fairest model". The data showed they differ, so the right answer is a documented trade-off with stakeholders, not a single metric.

**Q22. What would you do differently?**
I'd separate research from serving code from day one. The serving trainer (`src/train_serving.py`) came later, and it's cleaner: three-way split, a single artefact, and a generated model card.

## 6. Questions to ask them

- How do you set decision thresholds today: business cost, risk appetite or fixed cut-offs?
- How are models validated before release (independent model-risk review, SR 11-7 style)?
- What's the lag between scoring and labels, and how do you monitor in the meantime?
