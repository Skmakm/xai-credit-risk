"""
Train the *serving* model bundle — the single artefact the API and demo load.

Differences from the research pipeline (``main.py``):

* **Three-way split** (train / validation / test). Validation data is used
  for probability calibration and threshold selection, so the reported test
  metrics stay honest.
* **Probability calibration.** ``class_weight="balanced"`` inflates raw
  LightGBM scores; isotonic regression on the validation set maps them back
  to real default probabilities (checked with the Brier score).
* **Cost-based decision threshold.** A missed default (false negative) costs
  the lender far more than a wrongly declined good customer (false positive).
  The threshold minimises expected cost on validation data instead of using
  an arbitrary 0.5.
* **Fairness gate.** Disparate impact of approval rates across gender and
  education is computed at the chosen threshold and recorded.
* **Self-describing artefact.** ``artifacts/serving_bundle.joblib`` holds
  model + preprocessor + calibrator + threshold; ``artifacts/metadata.json``
  holds metrics, data fingerprint and library versions; ``MODEL_CARD.md`` is
  regenerated from that metadata.

Usage::

    python -m src.train_serving            # downloads UCI data from OpenML
    make train-serving
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    BASE_DIR,
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DIR_THRESHOLD,
    EDUCATION_MAP,
    GENDER_MAP,
    LGBM_PARAMS,
    SEED,
    SERVING_BUNDLE_PATH,
    SERVING_METADATA_PATH,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.preprocessor import CreditRiskPreprocessor
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN

MODEL_ID = "lightgbm-calibrated"


# ── Bundle ───────────────────────────────────────────────────────────


@dataclass
class ServingBundle:
    """Everything needed to score one borrower, in one picklable object."""

    model: Any
    preprocessor: CreditRiskPreprocessor
    calibrator: IsotonicRegression | None
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def raw_scores(self, raw: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(raw[FEATURE_COLUMNS])
        return np.asarray(self.model.predict_proba(X)[:, 1])

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default for raw (unscaled) features."""
        scores = self.raw_scores(raw)
        if self.calibrator is None:
            return scores
        return np.asarray(self.calibrator.predict(scores))


# ── Pure helpers (unit-tested) ───────────────────────────────────────


def expected_cost(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
) -> float:
    """Average misclassification cost per applicant at *threshold*."""
    y_true = np.asarray(y_true)
    pred = np.asarray(proba) >= threshold
    fn = np.sum((y_true == 1) & ~pred)
    fp = np.sum((y_true == 0) & pred)
    return float((cost_fn * fn + cost_fp * fp) / len(y_true))


def select_cost_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    cost_fn: float = COST_FALSE_NEGATIVE,
    cost_fp: float = COST_FALSE_POSITIVE,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return ``(threshold, cost)`` minimising expected cost over *grid*.

    With perfectly calibrated probabilities the Bayes-optimal threshold is
    ``cost_fp / (cost_fp + cost_fn)``; the empirical search is robust to
    residual miscalibration.
    """
    if grid is None:
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [expected_cost(y_true, proba, t, cost_fn, cost_fp) for t in grid]
    best = int(np.argmin(costs))
    return float(grid[best]), float(costs[best])


def classification_metrics(
    y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, float]:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, proba)),
        "Brier": float(brier_score_loss(y_true, proba)),
    }


def disparate_impact(
    groups: pd.Series, approved: np.ndarray, label_map: dict[int, str]
) -> dict[str, Any]:
    """Approval-rate ratio of the least- to most-favoured group (80% rule)."""
    labels = groups.map(label_map).fillna("Other").to_numpy()
    rates = (
        pd.Series(np.asarray(approved, dtype=float)).groupby(labels).mean().to_dict()
    )
    lo, hi = min(rates.values()), max(rates.values())
    ratio = float(lo / hi) if hi > 0 else 0.0
    return {
        "approval_rates": {k: round(float(v), 4) for k, v in rates.items()},
        "dir": round(ratio, 4),
        "passes_80pct_rule": ratio >= DIR_THRESHOLD,
    }


def data_fingerprint(df: pd.DataFrame) -> str:
    """Stable SHA-256 of the training frame (detects silent data changes)."""
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=BASE_DIR,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


# ── Training ─────────────────────────────────────────────────────────


def train_bundle(data: pd.DataFrame, seed: int = SEED) -> ServingBundle:
    """Fit, calibrate, choose threshold, and evaluate on untouched test data."""
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN].astype(int)

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed
    )
    val_frac = VALIDATION_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_frac, stratify=y_rest, random_state=seed
    )

    pre = CreditRiskPreprocessor("standard")
    pre.target_column = TARGET_COLUMN
    pre.fit(X_train)  # train-only fit: no leakage into val/test

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(pre.transform(X_train), y_train)

    bundle = ServingBundle(
        model=model, preprocessor=pre, calibrator=None, threshold=0.5
    )

    raw_val = bundle.raw_scores(X_val)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(raw_val, y_val)
    bundle.calibrator = calibrator

    cal_val = bundle.predict_proba(X_val)
    threshold, val_cost = select_cost_threshold(y_val.to_numpy(), cal_val)
    bundle.threshold = threshold

    # ── Honest evaluation on the untouched test split ────────────────
    raw_test = bundle.raw_scores(X_test)
    cal_test = bundle.predict_proba(X_test)
    y_test_np = y_test.to_numpy()

    approved = cal_test < threshold
    fairness = {
        "gender": disparate_impact(X_test["x2"], approved, GENDER_MAP),
        "education": disparate_impact(X_test["x3"], approved, EDUCATION_MAP),
    }

    bundle.metadata = {
        "model_id": MODEL_ID,
        "model_version": f"{MODEL_ID}-{data_fingerprint(X_train)[:8]}",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "seed": seed,
        "data": {
            "source": "OpenML default-of-credit-card-clients v1 (UCI)",
            "rows": {
                "train": len(X_train),
                "validation": len(X_val),
                "test": len(X_test),
            },
            "default_rate": round(float(y.mean()), 4),
            "train_fingerprint": data_fingerprint(X_train),
        },
        "hyperparameters": {k: v for k, v in LGBM_PARAMS.items() if k != "verbose"},
        "decision_policy": {
            "threshold": threshold,
            "cost_false_negative": COST_FALSE_NEGATIVE,
            "cost_false_positive": COST_FALSE_POSITIVE,
            "validation_expected_cost": round(val_cost, 4),
            "test_expected_cost": round(
                expected_cost(y_test_np, cal_test, threshold), 4
            ),
            "test_expected_cost_at_0.5_uncalibrated": round(
                expected_cost(y_test_np, raw_test, 0.5), 4
            ),
        },
        "test_metrics": {
            "calibrated_at_policy_threshold": {
                k: round(v, 4)
                for k, v in classification_metrics(
                    y_test_np, cal_test, threshold
                ).items()
            },
            "uncalibrated_at_0.5": {
                k: round(v, 4)
                for k, v in classification_metrics(y_test_np, raw_test, 0.5).items()
            },
        },
        "fairness": fairness,
        "environment": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
    }
    return bundle


# ── Model card ───────────────────────────────────────────────────────


def render_model_card(meta: dict[str, Any]) -> str:
    cal = meta["test_metrics"]["calibrated_at_policy_threshold"]
    unc = meta["test_metrics"]["uncalibrated_at_0.5"]
    pol = meta["decision_policy"]
    rows = meta["data"]["rows"]

    def fair_rows(name: str) -> str:
        f = meta["fairness"][name]
        rates = ", ".join(
            f"{k}: {v:.1%}" for k, v in sorted(f["approval_rates"].items())
        )
        status = "pass" if f["passes_80pct_rule"] else "**FAIL**"
        return f"| {name.title()} | {rates} | {f['dir']:.3f} | {status} |"

    metric_rows = "\n".join(
        f"| {m} | {unc[m]:.3f} | {cal[m]:.3f} |"
        for m in ("Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Brier")
    )

    return f"""# Model Card — Credit Default Scoring (`{meta["model_version"]}`)

> Generated by `python -m src.train_serving` on {meta["trained_at"]} (git `{meta["git_sha"]}`).
> Do not edit by hand; retrain to regenerate.

## Intended use
Estimate the probability that a credit-card customer defaults on next month's
payment, and return the top reasons behind the score, to **support** a human
credit decision. Not intended for fully automated adverse decisions, for
populations outside Taiwan 2005 credit-card holders, or for any purpose that
uses gender/education as a decision lever.

## Model
* LightGBM gradient-boosted trees, `class_weight="balanced"`, {meta["hyperparameters"]["n_estimators"]} trees.
* Isotonic probability calibration fitted on a held-out validation split.
* Explanations: exact TreeSHAP on the uncalibrated log-odds model (calibration
  is monotonic, so feature rankings and signs are preserved).

## Data
* Source: {meta["data"]["source"]}; default rate {meta["data"]["default_rate"]:.1%}.
* Stratified split — train {rows["train"]:,} / validation {rows["validation"]:,} / test {rows["test"]:,} (seed {meta["seed"]}).
* Train-data fingerprint `{meta["data"]["train_fingerprint"]}`; schema enforced by pandera (`src/schema.py`).

## Decision policy
A missed default is assumed to cost **{pol["cost_false_negative"]:g}x** a wrongly declined good
customer. The threshold minimising expected cost on validation data is
**{pol["threshold"]:.2f}** (reject if P(default) >= threshold).

| Expected cost per applicant (test) | Value |
|:---|---:|
| Naive policy (raw score, 0.5 cut-off) | {pol["test_expected_cost_at_0.5_uncalibrated"]:.4f} |
| Calibrated + cost-optimal threshold | {pol["test_expected_cost"]:.4f} |

## Performance (untouched test split)
| Metric | Raw score @ 0.5 | Calibrated @ {pol["threshold"]:.2f} |
|:---|---:|---:|
{metric_rows}

Brier score is lower-is-better and measures probability quality; it is the main
reason for calibration (balanced class weights inflate raw scores).

## Fairness (approval rates at the policy threshold, test split)
| Attribute | Approval rate by group | Disparate impact ratio | 80% rule |
|:---|:---|---:|:---:|
{fair_rows("gender")}
{fair_rows("education")}

Gender and education are present in the dataset and used by the model, which
mirrors the original research setup. In a regulated deployment they would be
excluded from features and retained only for monitoring; see the README
"Limitations" section.

## Limitations & risks
* Data is from 2005 Taiwan; macro conditions and products differ today, so
  expect drift (monitored with Evidently, `make drift`).
* Isotonic calibration can be step-shaped with small validation sets.
* Cost ratio is an assumption and should be set by the credit-risk owner.

## Environment
{", ".join(f"{k} {v}" for k, v in meta["environment"].items())}
"""


def save_bundle(
    bundle: ServingBundle,
    bundle_path: Path = SERVING_BUNDLE_PATH,
    metadata_path: Path = SERVING_METADATA_PATH,
    card_path: Path | None = BASE_DIR / "MODEL_CARD.md",
) -> None:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    metadata_path.write_text(json.dumps(bundle.metadata, indent=2) + "\n")
    if card_path is not None:
        card_path.write_text(render_model_card(bundle.metadata))


def main() -> None:
    from src.data_loader import CreditRiskDataLoader

    data = CreditRiskDataLoader().load_uci_credit_card()
    bundle = train_bundle(data)
    save_bundle(bundle)

    meta = bundle.metadata
    print(
        f"\nSaved {SERVING_BUNDLE_PATH.relative_to(BASE_DIR)} ({meta['model_version']})"
    )
    print(f"Policy threshold: {meta['decision_policy']['threshold']:.2f}")
    print(json.dumps(meta["test_metrics"], indent=2))
    print(json.dumps(meta["fairness"], indent=2))
    print(f"Artefacts in {ARTIFACTS_DIR}")


if __name__ == "__main__":
    # Re-import under the package name so the pickled ServingBundle class is
    # ``src.train_serving.ServingBundle`` (not ``__main__.ServingBundle``),
    # otherwise the API cannot unpickle the artefact.
    from src.train_serving import main as _main

    _main()
