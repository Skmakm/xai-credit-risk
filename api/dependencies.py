"""Model context: artefacts loaded once, shared across requests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from src.config import (
    DATA_DIR,
    MODELS_DIR,
    PRODUCTION_MODELS_DIR,
    RESULTS_DIR,
)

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


def load_context() -> ModelContext:
    """Load model + scaler + explainer; fail fast with a clear message."""
    model_path = _resolve_model_path()
    preprocessor_path = DATA_DIR / "preprocessor.pkl"

    for path in (model_path, preprocessor_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artefact missing: {path}. "
                f"Run `make train` (or `python main.py`) before starting "
                f"the API, or mount the artefacts into the container."
            )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    import shap

    explainer = shap.TreeExplainer(model)

    return ModelContext(
        model=model,
        preprocessor=preprocessor,
        explainer=explainer,
        feature_names=[f"x{i}" for i in range(1, 24)],
        model_version=_resolve_version(model_path),
        holdout_metrics=_load_holdout_metrics(),
    )
