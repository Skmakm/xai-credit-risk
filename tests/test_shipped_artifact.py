"""Contract test for the committed serving artefact (what Docker ships)."""

from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest
from api.features import to_model_columns
from api.schemas import EXAMPLE_APPLICANT
from src.config import SERVING_BUNDLE_PATH, SERVING_METADATA_PATH
from src.schema import FEATURE_COLUMNS

pytestmark = pytest.mark.skipif(
    not SERVING_BUNDLE_PATH.exists(), reason="no serving bundle committed"
)


def test_bundle_unpickles_from_package_path() -> None:
    bundle = joblib.load(SERVING_BUNDLE_PATH)
    # A bundle pickled from `__main__` cannot be loaded by the API process.
    assert type(bundle).__module__ == "src.train_serving"


def test_bundle_matches_metadata_and_scores_golden_applicant() -> None:
    bundle = joblib.load(SERVING_BUNDLE_PATH)
    meta = json.loads(SERVING_METADATA_PATH.read_text())
    assert bundle.metadata["model_version"] == meta["model_version"]
    assert bundle.threshold == meta["decision_policy"]["threshold"]

    frame = pd.DataFrame([to_model_columns(EXAMPLE_APPLICANT)])[FEATURE_COLUMNS]
    p = float(bundle.predict_proba(frame)[0])
    assert 0.0 <= p <= 1.0


def test_bundle_meets_quality_floor() -> None:
    meta = json.loads(SERVING_METADATA_PATH.read_text())
    m = meta["test_metrics"]["calibrated_at_policy_threshold"]
    assert m["ROC-AUC"] >= 0.75
    # Calibration must not make probabilities worse than the raw scores
    assert m["Brier"] <= meta["test_metrics"]["uncalibrated_at_0.5"]["Brier"]
