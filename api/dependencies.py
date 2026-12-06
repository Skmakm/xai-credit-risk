"""Model context: artefacts loaded once at startup, shared across requests.

Load order:

1. ``MODEL_BUNDLE_PATH`` env var, else ``artifacts/serving_bundle.joblib``:
   the calibrated model + cost-optimal threshold produced by
   ``python -m src.train_serving`` (baked into the Docker image).
2. Legacy research artefacts (``models/production`` promoted via MLflow, or
   ``models/lightgbm.pkl`` + ``data/preprocessor.pkl``) for local workflows.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from src.config import (
    DATA_DIR,
    DECISION_THRESHOLD,
    MODELS_DIR,
    PRODUCTION_MODELS_DIR,
    RESULTS_DIR,
    SERVING_BUNDLE_PATH,
)
from src.schema import FEATURE_COLUMNS

MODEL_ID = "lightgbm"


@dataclass
class ModelContext:
    """Everything the scoring service needs, loaded at startup."""

    model: Any
    preprocessor: Any
    explainer: Any
    feature_names: list[str]
    model_version: str
    holdout_metrics: dict[str, float] = field(default_factory=dict)
    calibrator: Any = None
    decision_threshold: float = DECISION_THRESHOLD
    model_id: str = MODEL_ID
    metadata: dict[str, Any] = field(default_factory=dict)

    def scale(self, raw: pd.DataFrame) -> pd.DataFrame:
        return self.preprocessor.transform(raw[FEATURE_COLUMNS])

    def score(self, raw: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Return (calibrated default probabilities, scaled frame)."""
        scaled = self.scale(raw)
        proba = np.asarray(self.model.predict_proba(scaled)[:, 1])
        if self.calibrator is not None:
            proba = np.asarray(self.calibrator.predict(proba))
        return np.clip(proba, 0.0, 1.0), scaled

    def shap_values(self, scaled: pd.DataFrame) -> np.ndarray:
        sv = self.explainer.shap_values(scaled)
        if isinstance(sv, list):  # older shap: [class0, class1]
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:  # (n, features, classes)
            sv = sv[:, :, 1]
        return sv.reshape(len(scaled), -1)[:, : len(FEATURE_COLUMNS)]

    def base_value(self) -> float:
        base = self.explainer.expected_value
        if isinstance(base, list | np.ndarray) and np.ndim(base) > 0:
            base = np.asarray(base).ravel()[-1]
        return float(base)


def _bundle_path() -> Path:
    env = os.environ.get("MODEL_BUNDLE_PATH")
    return Path(env) if env else SERVING_BUNDLE_PATH


def _resolve_model_path() -> Path:
    """Prefer a promoted production artefact, fall back to training output."""
    if (PRODUCTION_MODELS_DIR / "promotion_metadata.json").exists():
        meta = json.loads(
            (PRODUCTION_MODELS_DIR / "promotion_metadata.json").read_text()
        )
        candidate = Path(meta["artifact"])
        if candidate.exists():
            return candidate
    return MODELS_DIR / f"{MODEL_ID}.pkl"


def _resolve_version(model_path: Path) -> str:
    meta_path = PRODUCTION_MODELS_DIR / "promotion_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        return f"mlflow:{meta['run_id'][:8]}"
    if model_path.exists():
        return f"local:{model_path.stat().st_mtime_ns}"
    return "unknown"


def _load_holdout_metrics() -> dict[str, float]:
    csv = RESULTS_DIR / "results.csv"
    if not csv.exists():
        return {}
    df = pd.read_csv(csv).set_index("Model")
    if MODEL_ID not in df.index:
        return {}
    return {k: float(v) for k, v in df.loc[MODEL_ID].items()}


def _load_bundle_context(path: Path) -> ModelContext:
    import shap

    bundle = joblib.load(path)
    meta: dict[str, Any] = bundle.metadata
    metrics = meta.get("test_metrics", {}).get("calibrated_at_policy_threshold", {})
    return ModelContext(
        model=bundle.model,
        preprocessor=bundle.preprocessor,
        explainer=shap.TreeExplainer(bundle.model),
        feature_names=list(FEATURE_COLUMNS),
        model_version=meta.get("model_version", "bundle"),
        holdout_metrics={k: float(v) for k, v in metrics.items()},
        calibrator=bundle.calibrator,
        decision_threshold=float(bundle.threshold),
        model_id=meta.get("model_id", MODEL_ID),
        metadata=meta,
    )


def _load_legacy_context() -> ModelContext:
    model_path = _resolve_model_path()
    preprocessor_path = DATA_DIR / "preprocessor.pkl"

    for path in (model_path, preprocessor_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artefact missing: {path} (and no serving "
                f"bundle at {_bundle_path()}). Run `make train-serving` "
                f"(or `python -m src.train_serving`) before starting the API."
            )

    import shap

    model = joblib.load(model_path)
    return ModelContext(
        model=model,
        preprocessor=joblib.load(preprocessor_path),
        explainer=shap.TreeExplainer(model),
        feature_names=list(FEATURE_COLUMNS),
        model_version=_resolve_version(model_path),
        holdout_metrics=_load_holdout_metrics(),
    )


def load_context() -> ModelContext:
    """Load model + scaler + explainer; fail fast with a clear message."""
    bundle = _bundle_path()
    if bundle.exists():
        return _load_bundle_context(bundle)
    return _load_legacy_context()
