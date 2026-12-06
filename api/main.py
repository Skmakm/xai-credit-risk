"""FastAPI application factory.

Usage::

    uvicorn api.main:app --port 8000

Interactive docs: http://localhost:8000/docs

Routes
------
* ``/v1/*``          public contract: readable feature names, calibrated
                     probabilities, cost-optimal threshold, reason codes
* ``/predict`` etc.  legacy ``x1..x23`` contract, kept for compatibility
                     (marked deprecated in OpenAPI)
* ``/health``        liveness; ``/ready`` readiness; ``/metrics`` Prometheus
"""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from src.schema import FEATURE_COLUMNS, validate_features

from api.dependencies import ModelContext, load_context
from api.features import (
    LABELS,
    MODEL_TO_READABLE,
    PROTECTED_MODEL_COLUMNS,
    to_model_columns,
)
from api.observability import (
    DECISIONS,
    DEFAULT_PROBABILITY,
    configure_logging,
    log_event,
    logger,
    request_context_middleware,
    request_id_var,
)
from api.schemas import (
    EXAMPLE_APPLICANT,
    BatchScoreRequest,
    BatchScoreResponse,
    Contribution,
    CreditFeatures,
    ExplainRequest,
    ExplainResponse,
    ExplainV1Request,
    ExplainV1Response,
    HealthResponse,
    ModelInfoResponse,
    ModelInfoV1,
    PredictRequest,
    PredictResponse,
    Reason,
    ScoreRequest,
    ScoreResponse,
    ScoreResult,
)
from api.settings import get_settings

API_VERSION = "2.0.0"
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(_api_key_header)) -> None:
    """Enforce ``X-API-Key`` when the ``API_KEY`` env var is set."""
    expected = get_settings().api_key
    if expected is None:
        return
    if key is None or not secrets.compare_digest(key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def risk_band(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "high"
    if probability >= threshold / 2:
        return "medium"
    return "low"


def create_app(context: ModelContext | None = None) -> FastAPI:
    """Build the scoring app.

    Parameters
    ----------
    context:
        Pre-loaded model context (tests inject a deterministic stub);
        production loads real artefacts inside the lifespan so a missing
        artefact aborts startup with a clear, actionable message.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ctx = context if context is not None else load_context()
        # Warm-up + self-test: a golden applicant must score in [0, 1]
        # before the instance reports ready (also JIT-warms SHAP).
        frame = _validated_frame(to_model_columns(EXAMPLE_APPLICANT))
        proba, scaled = ctx.score(frame)
        ctx.shap_values(scaled)
        if not 0.0 <= float(proba[0]) <= 1.0:  # pragma: no cover - defensive
            raise RuntimeError("Model self-test failed: probability out of range")
        app.state.context = ctx
        log_event(
            "model_loaded",
            model_version=ctx.model_version,
            threshold=ctx.decision_threshold,
            environment=settings.environment,
        )
        yield

    app = FastAPI(
        title="XAI Credit Risk API",
        version=API_VERSION,
        description=(
            "Credit default scoring with calibrated probabilities, a "
            "cost-optimal decision threshold and SHAP reason codes.\n\n"
            "Start with **POST /v1/score** or **POST /v1/explain**. "
            "Scoring endpoints require an `X-API-Key` header when the "
            "server runs with `API_KEY` set."
        ),
        lifespan=lifespan,
    )
    app.middleware("http")(request_context_middleware)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_error")
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "request_id": request.headers.get("X-Request-ID", "-"),
            },
        )

    def get_context() -> ModelContext:
        return app.state.context

    # ── helpers ──────────────────────────────────────────────────────
    def _validated_frame(features: dict) -> pd.DataFrame:
        return _validated_frames([features])

    def _validated_frames(rows: list[dict]) -> pd.DataFrame:
        """Assemble + validate frames at the serving boundary (pandera)."""
        import pandera.pandas as pa

        frame = pd.DataFrame(rows)
        try:
            validate_features(frame)
        except pa.errors.SchemaErrors as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Input violates dataset contract: {exc}",
            ) from exc
        return frame[FEATURE_COLUMNS]

    def _results(
        ctx: ModelContext, proba: np.ndarray, threshold: float | None
    ) -> list[ScoreResult]:
        cut = ctx.decision_threshold if threshold is None else threshold
        out = []
        for p in proba:
            p = float(p)
            decision = "reject" if p >= cut else "approve"
            DECISIONS.labels(decision).inc()
            DEFAULT_PROBABILITY.observe(p)
            out.append(
                ScoreResult(
                    probability_of_default=round(p, 6),
                    decision=decision,
                    risk_band=risk_band(p, cut),
                    threshold=cut,
                )
            )
        return out

    # ── ops endpoints ────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(ctx: ModelContext = Depends(get_context)) -> HealthResponse:
        """Liveness: the process is up and a model is loaded."""
        return HealthResponse(status="ok", model_version=ctx.model_version)

    @app.get("/ready", tags=["ops"])
    def ready(request: Request) -> JSONResponse:
        """Readiness: model loaded and self-test passed during startup."""
        ok = getattr(request.app.state, "context", None) is not None
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"ready": ok},
        )

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ── v1: public contract ──────────────────────────────────────────
    v1_deps = [Depends(require_api_key)]

    @app.get("/v1/model-info", response_model=ModelInfoV1, tags=["v1"])
    def model_info_v1(ctx: ModelContext = Depends(get_context)) -> ModelInfoV1:
        policy = ctx.metadata.get("decision_policy", {})
        cost_ratio = None
        if policy:
            cost_ratio = policy["cost_false_negative"] / policy["cost_false_positive"]
        return ModelInfoV1(
            model_id=ctx.model_id,
            model_version=ctx.model_version,
            decision_threshold=ctx.decision_threshold,
            cost_ratio_fn_to_fp=cost_ratio,
            test_metrics=ctx.holdout_metrics,
            fairness=ctx.metadata.get("fairness", {}),
            features={MODEL_TO_READABLE[c]: LABELS[c] for c in FEATURE_COLUMNS},
            trained_at=ctx.metadata.get("trained_at"),
        )

    @app.post(
        "/v1/score", response_model=ScoreResponse, tags=["v1"], dependencies=v1_deps
    )
    def score_v1(
        request: ScoreRequest, ctx: ModelContext = Depends(get_context)
    ) -> ScoreResponse:
        """Score one applicant: calibrated probability + approve/reject."""
        frame = _validated_frame(to_model_columns(request.applicant.model_dump()))
        proba, _ = ctx.score(frame)
        result = _results(ctx, proba, request.threshold)[0]
        log_event(
            "scored",
            model_version=ctx.model_version,
            probability=result.probability_of_default,
            decision=result.decision,
        )
        return ScoreResponse(
            **result.model_dump(),
            model_version=ctx.model_version,
            request_id=request_id_var.get(),
        )

    @app.post(
        "/v1/score/batch",
        response_model=BatchScoreResponse,
        tags=["v1"],
        dependencies=v1_deps,
    )
    def score_batch_v1(
        request: BatchScoreRequest, ctx: ModelContext = Depends(get_context)
    ) -> BatchScoreResponse:
        """Score up to ``MAX_BATCH_SIZE`` applicants in one vectorised call."""
        limit = get_settings().max_batch_size
        if len(request.applicants) > limit:
            raise HTTPException(
                status_code=413, detail=f"Batch too large (max {limit} applicants)"
            )
        frame = _validated_frames(
            [to_model_columns(a.model_dump()) for a in request.applicants]
        )
        proba, _ = ctx.score(frame)
        results = _results(ctx, proba, request.threshold)
        log_event("scored_batch", model_version=ctx.model_version, count=len(results))
        return BatchScoreResponse(
            model_version=ctx.model_version,
            request_id=request_id_var.get(),
            count=len(results),
            results=results,
        )

    @app.post(
        "/v1/explain",
        response_model=ExplainV1Response,
        tags=["v1"],
        dependencies=v1_deps,
    )
    def explain_v1(
        request: ExplainV1Request, ctx: ModelContext = Depends(get_context)
    ) -> ExplainV1Response:
        """Score + SHAP reason codes, and adverse-action reasons for declines."""
        raw = _validated_frame(to_model_columns(request.applicant.model_dump()))
        proba, scaled = ctx.score(raw)
        result = _results(ctx, proba, request.threshold)[0]
        sv = ctx.shap_values(scaled)[0]

        ranked = sorted(
            zip(FEATURE_COLUMNS, sv, strict=True), key=lambda t: abs(t[1]), reverse=True
        )
        reasons = [
            Reason(
                feature=MODEL_TO_READABLE[col],
                label=LABELS[col],
                value=float(raw[col].iloc[0]),
                contribution=round(float(val), 6),
                direction="increases_risk" if val > 0 else "decreases_risk",
            )
            for col, val in ranked[: request.top_n]
        ]
        adverse = [
            LABELS[col]
            for col, val in ranked
            if val > 0 and col not in PROTECTED_MODEL_COLUMNS
        ][:4]

        return ExplainV1Response(
            **result.model_dump(),
            model_version=ctx.model_version,
            request_id=request_id_var.get(),
            base_value=ctx.base_value(),
            reasons=reasons,
            adverse_action_reasons=adverse if result.decision == "reject" else [],
        )

    # ── legacy x1..x23 contract (deprecated) ─────────────────────────
    @app.get(
        "/model-info",
        response_model=ModelInfoResponse,
        tags=["legacy"],
        deprecated=True,
    )
    def model_info(ctx: ModelContext = Depends(get_context)) -> ModelInfoResponse:
        return ModelInfoResponse(
            model_id="lightgbm",
            model_version=ctx.model_version,
            decision_threshold=ctx.decision_threshold,
            holdout_metrics=ctx.holdout_metrics,
            feature_names=ctx.feature_names,
        )

    @app.post(
        "/predict",
        response_model=PredictResponse,
        tags=["legacy"],
        deprecated=True,
        dependencies=v1_deps,
    )
    def predict(
        request: PredictRequest, ctx: ModelContext = Depends(get_context)
    ) -> PredictResponse:
        frame = _legacy_frame(request.features)
        proba, _ = ctx.score(frame)
        result = _results(ctx, proba, request.threshold)[0]
        return PredictResponse(
            probability=result.probability_of_default,
            decision=result.decision == "reject",
            threshold=result.threshold,
            model_id="lightgbm",
        )

    @app.post(
        "/explain",
        response_model=ExplainResponse,
        tags=["legacy"],
        deprecated=True,
        dependencies=v1_deps,
    )
    def explain(
        request: ExplainRequest, ctx: ModelContext = Depends(get_context)
    ) -> ExplainResponse:
        raw = _legacy_frame(request.features)
        _, scaled = ctx.score(raw)
        sv = ctx.shap_values(scaled)[0]
        contributions = sorted(
            (
                Contribution(
                    feature=feat,
                    value=float(raw[feat].iloc[0]),
                    contribution=float(val),
                )
                for feat, val in zip(FEATURE_COLUMNS, sv, strict=True)
            ),
            key=lambda c: abs(c.contribution),
            reverse=True,
        )[: request.top_n]
        return ExplainResponse(
            model_id="lightgbm",
            base_value=ctx.base_value(),
            contributions=contributions,
        )

    def _legacy_frame(features: CreditFeatures) -> pd.DataFrame:
        return _validated_frame(features.model_dump())

    return app


app = create_app()
