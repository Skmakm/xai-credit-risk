"""
Shared utilities consumed by training, evaluation, fairness, and SHAP
modules.  Every helper that was previously copy-pasted across files lives
here exactly once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    LGBM_PARAMS,
    LR_PARAMS,
    SEED,
    SHAP_BACKGROUND_SAMPLES,
    TABNET_FIT_PARAMS,
    TABNET_PARAMS,
    TEST_SIZE,
)

if TYPE_CHECKING:  # torch is an optional extra — never import it at module load
    pass

# ── Model factory (single definition used by training + CV) ──────────


def make_model(name: str) -> Any:
    """Return an un-fitted model instance for the given architecture slug.

    Parameters
    ----------
    name : str
        One of ``"logistic_regression"``, ``"lightgbm"``, ``"tabnet"``.

    Returns
    -------
    fitted-ready classifier
    """
    if name == "logistic_regression":
        return LogisticRegression(**LR_PARAMS)
    if name == "lightgbm":
        return lgb.LGBMClassifier(**LGBM_PARAMS)
    if name == "tabnet":
        from pytorch_tabnet.tab_model import (  # lazy: torch-free installs
            TabNetClassifier as _TabNetClassifier,
        )

        return _TabNetClassifier(**TABNET_PARAMS)
    raise ValueError(f"Unknown model: {name}")


def fit_model(model, X: pd.DataFrame, y: pd.Series) -> None:
    """Fit *model* in-place, handling the TabNet .values requirement."""
    cls = type(model).__name__.lower()
    if "tabnet" in cls:
        model.fit(
            X.values,
            y.values.astype(int),
            **TABNET_FIT_PARAMS,
        )
    else:
        model.fit(X, y)


# ── Prediction helper (used by evaluate, CV, fairness) ───────────────


def predict(model, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_pred, y_proba_class1)`` for any supported model.

    Handles the TabNet quirk where ``predict`` and ``predict_proba``
    may return 2-D arrays.
    """
    X_input = X.values if hasattr(X, "values") else np.asarray(X)
    y_pred = model.predict(X_input)
    y_proba = model.predict_proba(X_input)
    if y_pred.ndim > 1:
        y_pred = y_pred.flatten()
    if y_proba.ndim > 1:
        y_proba = y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba.flatten()
    return y_pred.astype(int), y_proba


# ── SHAP explainer factory (used by shap_explainer + shap_fairness) ──


def create_explainer(model, X_train: pd.DataFrame):
    """Return a model-appropriate SHAP explainer.

    * Logistic Regression -> ``LinearExplainer``
    * LightGBM            -> ``TreeExplainer``
    * TabNet / other      -> ``KernelExplainer`` (model-agnostic)
    """
    cls = type(model).__name__.lower()
    if "lgbm" in cls:
        return shap.TreeExplainer(model)
    if "logistic" in cls:
        return shap.LinearExplainer(model, X_train)
    background = shap.sample(X_train, SHAP_BACKGROUND_SAMPLES)
    return shap.KernelExplainer(model.predict_proba, background)


def compute_shap_values(
    explainer,
    X: pd.DataFrame,
    model,
) -> np.ndarray:
    """Compute SHAP values, normalising binary-classifier list output.

    Returns a 2-D ``np.ndarray`` of shape ``(n_samples, n_features)``
    representing SHAP values for the default class (class 1).
    """
    cls = type(model).__name__.lower()
    if "tabnet" in cls:
        sv = explainer.shap_values(X.values)
    else:
        sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[2] == 2:
        sv = sv[:, :, 1]
    return sv


# ── Raw-data loader (used by fairness_audit + shap_fairness) ─────────


def load_raw_test_split() -> tuple[pd.DataFrame, pd.Series]:
    """Reproduce the exact train/test split on raw (unscaled) data.

    This is needed by fairness modules that require the original
    categorical values of x2 (gender) and x3 (education), which are
    lost after StandardScaler.
    """
    from src.data_loader import CreditRiskDataLoader

    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()

    feature_cols = [c for c in data.columns if c != "default"]
    X = data[feature_cols]
    y = data["default"]

    _, X_test_raw, _, y_test_raw = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )
    return X_test_raw, y_test_raw


def load_preprocessed() -> dict:
    """Convenience wrapper — load ``data/preprocessed_data.pkl``."""
    return joblib.load(DATA_DIR / "preprocessed_data.pkl")


def align_indices(
    X_raw: pd.DataFrame,
    X_scaled: pd.DataFrame,
) -> pd.DataFrame:
    """Align *X_raw* to the row order of *X_scaled*."""
    if not X_raw.index.equals(X_scaled.index):
        X_raw = X_raw.loc[X_scaled.index]
    return X_raw
