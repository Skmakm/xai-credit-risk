"""FastAPI application factory.

Usage::

    uvicorn api.main:app --port 8000

Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from src.config import DECISION_THRESHOLD
from src.schema import FEATURE_COLUMNS, validate_features

from api.dependencies import ModelContext, load_context
from api.schemas import (
    Contribution,
    CreditFeatures,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)


def create_app(context: ModelContext | None = None) -> FastAPI:
    """Build the scoring app.

    Parameters
    ----------
    context:
        Pre-loaded model context (tests inject a deterministic stub);
        production loads real artefacts inside the lifespan so a missing
        artefact aborts startup with a clear, actionable message.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.context = context if context is not None else load_context()
        yield

    app = FastAPI(
        title="XAI Credit Risk API",
        version="1.1.0",
        description=(
            "Credit default scoring with SHAP explanations. "
            "LightGBM served from models/production when promoted, "
            "otherwise the latest training artefact."
        ),
        lifespan=lifespan,
    )

    def get_context() -> ModelContext:
        return app.state.context

    def _to_frame(features: CreditFeatures) -> pd.DataFrame:
        """Assemble + validate a 1-row frame at the serving boundary."""
        import pandera.pandas as pa

        frame = pd.DataFrame([features.model_dump()])
        try:
            validate_features(frame)
        except pa.errors.SchemaErrors as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Input violates dataset contract: {exc}",
            ) from exc
        return frame[FEATURE_COLUMNS]

    def _scale(ctx: ModelContext, frame: pd.DataFrame) -> pd.DataFrame:
        return ctx.preprocessor.transform(frame)

    @app.get("/health", response_model=HealthResponse)
    def health(
        ctx: ModelContext = Depends(get_context),
    ) -> HealthResponse:
        return HealthResponse(status="ok", model_version=ctx.model_version)

    @app.get("/model-info", response_model=ModelInfoResponse)
    def model_info(
        ctx: ModelContext = Depends(get_context),
    ) -> ModelInfoResponse:
        return ModelInfoResponse(
            model_id="lightgbm",
            model_version=ctx.model_version,
            decision_threshold=DECISION_THRESHOLD,
            holdout_metrics=ctx.holdout_metrics,
            feature_names=ctx.feature_names,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        ctx = app.state.context
        frame = _scale(ctx, _to_frame(request.features))
        proba = float(ctx.model.predict_proba(frame)[0, 1])
        return PredictResponse(
            probability=proba,
            decision=proba >= request.threshold,
            threshold=request.threshold,
            model_id="lightgbm",
        )

    @app.post("/explain", response_model=ExplainResponse)
    def explain(request: ExplainRequest) -> ExplainResponse:
        ctx = app.state.context
        raw = _to_frame(request.features)
        scaled = _scale(ctx, raw)

        sv = ctx.explainer.shap_values(scaled)
        if isinstance(sv, list):  # binary classifiers may return [class0, class1]
            sv = sv[1]
        sv = sv.flatten()[: len(FEATURE_COLUMNS)]

        contributions = sorted(
            (
                Contribution(
                    feature=feat,
                    value=float(raw[feat].iloc[0]),
                    contribution=float(val),
                )
                for feat, val in zip(FEATURE_COLUMNS, sv, strict=False)
            ),
            key=lambda c: abs(c.contribution),
            reverse=True,
        )[: request.top_n]

        base = ctx.explainer.expected_value
        if isinstance(base, list):
            base = base[1]

        return ExplainResponse(
            model_id="lightgbm",
            base_value=float(base),
            contributions=contributions,
        )

    return app


app = create_app()
