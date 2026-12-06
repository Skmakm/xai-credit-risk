"""v1 API: readable contract, calibration, batch, auth, observability."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pytest
import shap
from api.dependencies import ModelContext
from api.features import FEATURE_SPEC, PROTECTED_MODEL_COLUMNS, READABLE_TO_MODEL
from api.main import create_app, risk_band
from api.schemas import EXAMPLE_APPLICANT
from fastapi.testclient import TestClient
from sklearn.isotonic import IsotonicRegression
from src.preprocessor import CreditRiskPreprocessor
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN

from tests.conftest import make_synthetic_frame


@pytest.fixture(scope="module")
def calibrated_context() -> ModelContext:
    frame = make_synthetic_frame(800, seed=7)
    pre = CreditRiskPreprocessor("standard")
    pre.target_column = TARGET_COLUMN
    X_train, X_val, y_train, y_val = pre.split_data_transformed(
        frame, test_size=0.3, random_state=7
    )
    model = lgb.LGBMClassifier(n_estimators=20, verbose=-1, random_state=7)
    model.fit(X_train, y_train)
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    cal.fit(model.predict_proba(X_val)[:, 1], y_val)
    return ModelContext(
        model=model,
        preprocessor=pre,
        explainer=shap.TreeExplainer(model),
        feature_names=list(FEATURE_COLUMNS),
        model_version="v1-stub",
        holdout_metrics={"ROC-AUC": 0.77},
        calibrator=cal,
        decision_threshold=0.2,
        model_id="lightgbm-calibrated",
        metadata={
            "decision_policy": {"cost_false_negative": 5.0, "cost_false_positive": 1.0},
            "fairness": {"gender": {"dir": 0.95}},
            "trained_at": "2026-01-01T00:00:00+00:00",
        },
    )


@pytest.fixture(scope="module")
def client(calibrated_context):
    with TestClient(create_app(context=calibrated_context)) as tc:
        yield tc


@pytest.fixture()
def applicant() -> dict:
    return dict(EXAMPLE_APPLICANT)


def risky(applicant: dict) -> dict:
    return {**applicant, **{k: 3 for k in applicant if k.startswith("repay_status")}}


class TestFeatureMapping:
    def test_mapping_is_bijective_over_model_columns(self) -> None:
        assert sorted(READABLE_TO_MODEL.values(), key=lambda c: int(c[1:])) == (
            FEATURE_COLUMNS
        )
        assert len(FEATURE_SPEC) == 23

    def test_example_covers_every_feature(self) -> None:
        assert set(EXAMPLE_APPLICANT) == set(FEATURE_SPEC)


class TestScore:
    def test_default_uses_model_policy_threshold(self, client, applicant) -> None:
        r = client.post("/v1/score", json={"applicant": applicant})
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["probability_of_default"] <= 1.0
        assert body["threshold"] == 0.2
        assert body["decision"] in {"approve", "reject"}
        assert body["risk_band"] in {"low", "medium", "high"}
        assert body["model_version"] == "v1-stub"
        assert body["request_id"] == r.headers["X-Request-ID"]

    def test_request_id_is_propagated(self, client, applicant) -> None:
        r = client.post(
            "/v1/score", json={"applicant": applicant}, headers={"X-Request-ID": "abc"}
        )
        assert r.headers["X-Request-ID"] == "abc"
        assert r.json()["request_id"] == "abc"

    def test_threshold_override(self, client, applicant) -> None:
        low = client.post(
            "/v1/score", json={"applicant": applicant, "threshold": 0.001}
        )
        high = client.post(
            "/v1/score", json={"applicant": applicant, "threshold": 0.999}
        )
        assert low.json()["decision"] == "reject"
        assert high.json()["decision"] == "approve"

    def test_x_names_rejected_on_v1(self, client) -> None:
        r = client.post("/v1/score", json={"applicant": {"x1": 1}})
        assert r.status_code == 422

    @pytest.mark.parametrize(
        ("field", "value"), [("sex", 3), ("age", 15), ("paid_amount_sep", -5)]
    )
    def test_out_of_range_422(self, client, applicant, field, value) -> None:
        r = client.post("/v1/score", json={"applicant": {**applicant, field: value}})
        assert r.status_code == 422


class TestBatch:
    def test_batch_scores_each_applicant(self, client, applicant) -> None:
        payload = {"applicants": [applicant, risky(applicant), applicant]}
        r = client.post("/v1/score/batch", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 3
        p = [x["probability_of_default"] for x in body["results"]]
        assert p[0] == p[2]

    def test_batch_size_limit(self, client, applicant, monkeypatch) -> None:
        monkeypatch.setenv("MAX_BATCH_SIZE", "2")
        r = client.post("/v1/score/batch", json={"applicants": [applicant] * 3})
        assert r.status_code == 413

    def test_empty_batch_422(self, client) -> None:
        assert (
            client.post("/v1/score/batch", json={"applicants": []}).status_code == 422
        )


class TestExplainV1:
    def test_reasons_sorted_and_labelled(self, client, applicant) -> None:
        r = client.post("/v1/explain", json={"applicant": applicant, "top_n": 6})
        assert r.status_code == 200
        body = r.json()
        assert len(body["reasons"]) == 6
        mags = [abs(x["contribution"]) for x in body["reasons"]]
        assert mags == sorted(mags, reverse=True)
        for reason in body["reasons"]:
            assert reason["feature"] in FEATURE_SPEC
            assert reason["direction"] == (
                "increases_risk" if reason["contribution"] > 0 else "decreases_risk"
            )

    def test_adverse_action_reasons_exclude_protected(self, client, applicant) -> None:
        body = client.post(
            "/v1/explain", json={"applicant": risky(applicant), "threshold": 0.001}
        ).json()
        assert body["decision"] == "reject"
        protected = {
            FEATURE_SPEC[k][1]
            for k, v in FEATURE_SPEC.items()
            if v[0] in PROTECTED_MODEL_COLUMNS
        }
        assert body["adverse_action_reasons"]
        assert not set(body["adverse_action_reasons"]) & protected

    def test_no_adverse_reasons_when_approved(self, client, applicant) -> None:
        body = client.post(
            "/v1/explain", json={"applicant": applicant, "threshold": 0.999}
        ).json()
        assert body["decision"] == "approve"
        assert body["adverse_action_reasons"] == []


class TestModelInfoV1:
    def test_policy_and_features(self, client) -> None:
        body = client.get("/v1/model-info").json()
        assert body["decision_threshold"] == 0.2
        assert body["cost_ratio_fn_to_fp"] == 5.0
        assert body["features"]["credit_limit"] == "Credit limit"
        assert body["fairness"]["gender"]["dir"] == 0.95


class TestAuth:
    def test_key_required_when_configured(self, client, applicant, monkeypatch) -> None:
        monkeypatch.setenv("API_KEY", "s3cret")
        assert (
            client.post("/v1/score", json={"applicant": applicant}).status_code == 401
        )
        bad = client.post(
            "/v1/score", json={"applicant": applicant}, headers={"X-API-Key": "nope"}
        )
        assert bad.status_code == 401
        ok = client.post(
            "/v1/score", json={"applicant": applicant}, headers={"X-API-Key": "s3cret"}
        )
        assert ok.status_code == 200

    def test_ops_endpoints_stay_open(self, client, monkeypatch) -> None:
        monkeypatch.setenv("API_KEY", "s3cret")
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json() == {"ready": True}
        assert client.get("/metrics").status_code == 200


class TestObservability:
    def test_metrics_expose_request_and_decision_counters(
        self, client, applicant
    ) -> None:
        client.post("/v1/score", json={"applicant": applicant})
        text = client.get("/metrics").text
        assert (
            'http_requests_total{method="POST",route="/v1/score",status="200"}' in text
        )
        assert "credit_decisions_total" in text
        assert "credit_default_probability_bucket" in text

    def test_root_redirects_to_docs(self, client) -> None:
        r = client.get("/", follow_redirects=False)
        assert r.status_code in (302, 307)
        assert r.headers["location"] == "/docs"

    def test_risk_band_boundaries(self) -> None:
        assert risk_band(0.3, 0.2) == "high"
        assert risk_band(0.15, 0.2) == "medium"
        assert risk_band(0.05, 0.2) == "low"


class TestCalibration:
    def test_probabilities_come_from_calibrator(self, calibrated_context) -> None:
        import pandas as pd
        from api.features import to_model_columns

        frame = pd.DataFrame([to_model_columns(EXAMPLE_APPLICANT)])[FEATURE_COLUMNS]
        proba, scaled = calibrated_context.score(frame)
        raw = calibrated_context.model.predict_proba(scaled)[:, 1]
        expected = calibrated_context.calibrator.predict(raw)
        np.testing.assert_allclose(proba, expected)
