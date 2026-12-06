"""API endpoint tests — deterministic stub model (no real artefacts needed)."""

from __future__ import annotations

import lightgbm as lgb
import pytest
import shap
from api.dependencies import ModelContext
from api.main import create_app
from fastapi.testclient import TestClient
from src.preprocessor import CreditRiskPreprocessor
from src.schema import TARGET_COLUMN

from tests.conftest import make_synthetic_frame


@pytest.fixture(scope="module")
def stub_context(tmp_path_factory):
    """Train a tiny LightGBM + preprocessor on synthetic data."""
    frame = make_synthetic_frame(500, seed=42)

    pre = CreditRiskPreprocessor("standard")
    pre.target_column = TARGET_COLUMN
    X_train, X_test, y_train, y_test = pre.split_data_transformed(
        frame, test_size=0.2, random_state=42
    )

    model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X_train, y_train)

    return ModelContext(
        model=model,
        preprocessor=pre,
        explainer=shap.TreeExplainer(model),
        feature_names=[f"x{i}" for i in range(1, 24)],
        model_version="test-stub",
        holdout_metrics={"Accuracy": 0.75, "F1-Score": 0.5, "ROC-AUC": 0.8},
    )


@pytest.fixture(scope="module")
def client(stub_context):
    with TestClient(create_app(context=stub_context)) as tc:
        yield tc


@pytest.fixture()
def valid_features() -> dict:
    return {
        "x1": 200_000.0,
        "x2": 2,
        "x3": 2,
        "x4": 1,
        "x5": 34,
        "x6": 0,
        "x7": 0,
        "x8": 0,
        "x9": 0,
        "x10": 0,
        "x11": 0,
        "x12": 39_000.0,
        "x13": 38_000.0,
        "x14": 37_000.0,
        "x15": 36_000.0,
        "x16": 35_000.0,
        "x17": 34_000.0,
        "x18": 2_000.0,
        "x19": 2_000.0,
        "x20": 1_500.0,
        "x21": 1_000.0,
        "x22": 1_000.0,
        "x23": 1_000.0,
    }


class TestHealth:
    def test_health_reports_model_version(self, client) -> None:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_version"] == "test-stub"


class TestModelInfo:
    def test_metrics_and_features_exposed(self, client) -> None:
        r = client.get("/model-info")
        assert r.status_code == 200
        body = r.json()
        assert body["holdout_metrics"]["ROC-AUC"] == pytest.approx(0.8)
        assert len(body["feature_names"]) == 23
        assert body["model_id"] == "lightgbm"


class TestPredict:
    def test_valid_request(self, client, valid_features) -> None:
        r = client.post("/predict", json={"features": valid_features})
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["probability"] <= 1.0
        assert isinstance(body["decision"], bool)
        assert body["model_id"] == "lightgbm"
        assert body["threshold"] == 0.5

    def test_custom_threshold_flips_decision(self, client, valid_features) -> None:
        low = client.post(
            "/predict", json={"features": valid_features, "threshold": 0.01}
        ).json()
        high = client.post(
            "/predict", json={"features": valid_features, "threshold": 0.99}
        ).json()
        assert low["decision"] is True
        assert high["decision"] is False

    def test_out_of_range_feature_returns_422(self, client, valid_features) -> None:
        bad = {**valid_features, "x2": 9}  # gender must be 1 or 2
        r = client.post("/predict", json={"features": bad})
        assert r.status_code == 422
        assert "probability" not in r.json()

    def test_missing_feature_returns_422(self, client, valid_features) -> None:
        bad = {k: v for k, v in valid_features.items() if k != "x23"}
        r = client.post("/predict", json={"features": bad})
        assert r.status_code == 422

    def test_extra_field_rejected(self, client, valid_features) -> None:
        bad = {**valid_features, "x24": 1}
        r = client.post("/predict", json={"features": bad})
        assert r.status_code == 422

    def test_invalid_threshold_returns_422(self, client, valid_features) -> None:
        r = client.post("/predict", json={"features": valid_features, "threshold": 1.5})
        assert r.status_code == 422


class TestExplain:
    def test_top_n_sorted_contributions(self, client, valid_features) -> None:
        r = client.post("/explain", json={"features": valid_features, "top_n": 5})
        assert r.status_code == 200
        body = r.json()
        assert len(body["contributions"]) == 5
        mags = [abs(c["contribution"]) for c in body["contributions"]]
        assert mags == sorted(mags, reverse=True)
        for c in body["contributions"]:
            assert c["feature"].startswith("x")
            assert isinstance(c["value"], float)
        assert isinstance(body["base_value"], float)

    def test_default_top_n_is_ten(self, client, valid_features) -> None:
        body = client.post("/explain", json={"features": valid_features}).json()
        assert len(body["contributions"]) == 10

    def test_bad_top_n_returns_422(self, client, valid_features) -> None:
        r = client.post("/explain", json={"features": valid_features, "top_n": 99})
        assert r.status_code == 422


class TestDocs:
    def test_swagger_ui_available(self, client) -> None:
        r = client.get("/docs")
        assert r.status_code == 200
        assert b"swagger" in r.content.lower()

    def test_openapi_schema_lists_endpoints(self, client) -> None:
        r = client.get("/openapi.json")
        assert r.status_code == 200
        paths = r.json()["paths"]
        for ep in ("/health", "/model-info", "/predict", "/explain"):
            assert ep in paths


class TestStartupFailure:
    def test_missing_artefact_aborts_startup_with_clear_error(
        self, monkeypatch, tmp_path
    ) -> None:
        import api.dependencies as deps

        monkeypatch.setattr(deps, "MODELS_DIR", tmp_path / "nope")
        monkeypatch.setattr(deps, "PRODUCTION_MODELS_DIR", tmp_path / "nope2")
        monkeypatch.setattr(deps, "DATA_DIR", tmp_path / "nope3")
        monkeypatch.setattr(deps, "SERVING_BUNDLE_PATH", tmp_path / "no.joblib")
        monkeypatch.delenv("MODEL_BUNDLE_PATH", raising=False)

        with (
            pytest.raises(FileNotFoundError, match="missing"),
            TestClient(create_app(context=None)),
        ):
            pass  # pragma: no cover - startup must fail before yield


class TestProductionWiring:
    def test_endpoints_use_lifespan_loaded_context(
        self, monkeypatch, stub_context, valid_features
    ) -> None:
        """No injected context: endpoints must serve via app.state.context."""
        import api.main as api_main

        monkeypatch.setattr(api_main, "load_context", lambda: stub_context)
        with TestClient(create_app(context=None)) as tc:
            assert tc.get("/health").json()["model_version"] == "test-stub"
            body = tc.post("/predict", json={"features": valid_features}).json()
            assert 0.0 <= body["probability"] <= 1.0
