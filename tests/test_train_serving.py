"""Serving-bundle training: cost threshold, fairness, metadata, round-trip."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from src.train_serving import (
    ServingBundle,
    disparate_impact,
    expected_cost,
    render_model_card,
    save_bundle,
    select_cost_threshold,
    train_bundle,
)

from tests.conftest import make_synthetic_frame


class TestCost:
    def test_expected_cost_counts_fn_and_fp(self) -> None:
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.1, 0.8, 0.2])  # one FN, one FP at 0.5
        assert expected_cost(y, p, 0.5, cost_fn=5, cost_fp=1) == pytest.approx(1.5)

    def test_higher_fn_cost_lowers_threshold(self) -> None:
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 5000)
        y = rng.binomial(1, p)  # perfectly calibrated
        t_equal, _ = select_cost_threshold(y, p, cost_fn=1, cost_fp=1)
        t_fn5, _ = select_cost_threshold(y, p, cost_fn=5, cost_fp=1)
        assert t_fn5 < t_equal
        # Bayes-optimal threshold for calibrated scores is c_fp/(c_fp+c_fn)
        assert t_fn5 == pytest.approx(1 / 6, abs=0.05)
        assert t_equal == pytest.approx(0.5, abs=0.05)


class TestDisparateImpact:
    def test_ratio_and_rule(self) -> None:
        groups = pd.Series([1, 1, 2, 2])
        approved = np.array([1, 1, 1, 0])
        res = disparate_impact(groups, approved, {1: "A", 2: "B"})
        assert res["approval_rates"] == {"A": 1.0, "B": 0.5}
        assert res["dir"] == 0.5
        assert res["passes_80pct_rule"] is False


@pytest.fixture(scope="module")
def bundle() -> ServingBundle:
    return train_bundle(make_synthetic_frame(1500, seed=3), seed=3)


class TestTrainBundle:
    def test_threshold_in_range_and_probabilities_valid(self, bundle) -> None:
        assert 0.05 <= bundle.threshold <= 0.95
        frame = make_synthetic_frame(50, seed=9)
        p = bundle.predict_proba(frame)
        assert p.shape == (50,)
        assert ((p >= 0) & (p <= 1)).all()

    def test_metadata_complete(self, bundle) -> None:
        meta = bundle.metadata
        assert set(meta["data"]["rows"]) == {"train", "validation", "test"}
        assert meta["decision_policy"]["threshold"] == bundle.threshold
        for key in ("calibrated_at_policy_threshold", "uncalibrated_at_0.5"):
            assert "Brier" in meta["test_metrics"][key]
        assert {"gender", "education"} <= set(meta["fairness"])

    def test_save_roundtrip_and_model_card(self, bundle, tmp_path) -> None:
        import joblib

        save_bundle(
            bundle,
            bundle_path=tmp_path / "b.joblib",
            metadata_path=tmp_path / "m.json",
            card_path=tmp_path / "CARD.md",
        )
        loaded = joblib.load(tmp_path / "b.joblib")
        frame = make_synthetic_frame(10, seed=1)
        np.testing.assert_allclose(
            loaded.predict_proba(frame), bundle.predict_proba(frame)
        )
        assert json.loads((tmp_path / "m.json").read_text())["model_id"]
        card = (tmp_path / "CARD.md").read_text()
        assert "Model Card" in card and "Disparate impact" in card
        assert render_model_card(bundle.metadata) == card

    def test_api_loads_bundle(self, bundle, tmp_path, monkeypatch) -> None:
        from api.dependencies import load_context

        save_bundle(bundle, tmp_path / "b.joblib", tmp_path / "m.json", None)
        monkeypatch.setenv("MODEL_BUNDLE_PATH", str(tmp_path / "b.joblib"))
        ctx = load_context()
        assert ctx.decision_threshold == bundle.threshold
        assert ctx.calibrator is not None
        assert ctx.model_version == bundle.metadata["model_version"]
