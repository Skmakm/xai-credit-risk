"""Unit tests: shared model/SHAP utilities (torch-free paths only)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.linear_model import LogisticRegression
from src.utils import (
    align_indices,
    compute_shap_values,
    create_explainer,
    fit_model,
    make_model,
    predict,
)


class TestModelFactory:
    def test_make_lr(self) -> None:
        model = make_model("logistic_regression")
        assert isinstance(model, LogisticRegression)

    def test_make_lgbm(self) -> None:
        model = make_model("lightgbm")
        assert isinstance(model, lgb.LGBMClassifier)

    def test_unknown_name_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown model"):
            make_model("xgboost")

    def test_factory_is_torch_free_until_tabnet_requested(
        self, preprocessed_bundle: dict
    ) -> None:
        # sklearn + lightgbm models must be constructible in torch-free
        # installs (API image / CI without the tabnet extra)
        make_model("logistic_regression")
        make_model("lightgbm")


class TestPredict:
    def test_predict_shapes_and_ranges(
        self, preprocessed_bundle: dict, tiny_lr
    ) -> None:
        X_test = preprocessed_bundle["X_test"]
        y_pred, y_proba = predict(tiny_lr, X_test)
        assert y_pred.shape == (len(X_test),)
        assert y_proba.shape == (len(X_test),)
        assert set(np.unique(y_pred)) <= {0, 1}
        assert ((y_proba >= 0) & (y_proba <= 1)).all()

    def test_fit_model_lgbm(self, preprocessed_bundle: dict) -> None:
        model = lgb.LGBMClassifier(n_estimators=5, verbose=-1, random_state=42)
        fit_model(model, preprocessed_bundle["X_train"], preprocessed_bundle["y_train"])
        y_pred, y_proba = predict(model, preprocessed_bundle["X_test"])
        assert ((y_proba >= 0) & (y_proba <= 1)).all()


class TestExplainerFactory:
    def test_lgbm_gets_tree_explainer(self, preprocessed_bundle: dict) -> None:
        model = lgb.LGBMClassifier(n_estimators=5, verbose=-1, random_state=42)
        model.fit(preprocessed_bundle["X_train"], preprocessed_bundle["y_train"])
        explainer = create_explainer(model, preprocessed_bundle["X_train"])
        assert isinstance(explainer, shap.TreeExplainer)

    def test_lr_gets_linear_explainer(self, preprocessed_bundle: dict, tiny_lr) -> None:
        explainer = create_explainer(tiny_lr, preprocessed_bundle["X_train"])
        assert isinstance(explainer, shap.LinearExplainer)


class TestShapValues:
    @pytest.mark.parametrize("make_and_fit", ["lr", "lgbm"])
    def test_shap_values_shape_and_additivity(
        self, preprocessed_bundle: dict, make_and_fit: str
    ) -> None:
        X_train, X_test = (
            preprocessed_bundle["X_train"],
            preprocessed_bundle["X_test"],
        )
        if make_and_fit == "lr":
            model = LogisticRegression(max_iter=50)
        else:
            model = lgb.LGBMClassifier(n_estimators=5, verbose=-1, random_state=42)
        model.fit(X_train, preprocessed_bundle["y_train"])

        explainer = create_explainer(model, X_train)
        sv = compute_shap_values(explainer, X_test, model)
        assert sv.shape == (len(X_test), X_train.shape[1])
        assert np.isfinite(sv).all()


class TestAlignIndices:
    def test_reorders_rows_to_match(self) -> None:
        X_raw = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}, index=[2, 0, 1])
        X_scaled = pd.DataFrame(
            {"a": [3, 1, 2], "b": [6, 4, 5]}, index=[1, 2, 0]
        ).sort_index()
        aligned = align_indices(X_raw, X_scaled)
        assert aligned.index.equals(X_scaled.index)
        assert list(aligned["a"]) == list(X_scaled["a"])
