"""Pydantic v2 request/response contracts for the scoring API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# Range constraints mirror src/schema.py (single conceptual contract,
# enforced twice: pydantic per-request, pandera per-frame)


class CreditFeatures(BaseModel):
    """The 23 borrower features of the UCI credit dataset (raw values)."""

    model_config = ConfigDict(extra="forbid")

    x1: float = Field(..., ge=10_000, le=2_000_000, description="Credit limit (NT$)")
    x2: int = Field(..., ge=1, le=2, description="Gender: 1=male, 2=female")
    x3: int = Field(..., ge=0, le=6, description="Education level")
    x4: int = Field(..., ge=0, le=3, description="Marital status")
    x5: int = Field(..., ge=21, le=100, description="Age (years)")

    x6: int = Field(..., ge=-2, le=9, description="Repayment status, Sep")
    x7: int = Field(..., ge=-2, le=9, description="Repayment status, Aug")
    x8: int = Field(..., ge=-2, le=9, description="Repayment status, Jul")
    x9: int = Field(..., ge=-2, le=9, description="Repayment status, Jun")
    x10: int = Field(..., ge=-2, le=9, description="Repayment status, May")
    x11: int = Field(..., ge=-2, le=9, description="Repayment status, Apr")

    x12: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Sep (NT$)"
    )
    x13: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Aug (NT$)"
    )
    x14: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Jul (NT$)"
    )
    x15: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Jun (NT$)"
    )
    x16: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, May (NT$)"
    )
    x17: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Apr (NT$)"
    )

    x18: float = Field(
        ..., ge=0, le=2_000_000, description="Previous payment, Sep (NT$)"
    )
    x19: float = Field(
        ..., ge=0, le=2_000_000, description="Previous payment, Aug (NT$)"
    )
    x20: float = Field(
        ..., ge=0, le=2_000_000, description="Previous payment, Jul (NT$)"
    )
    x21: float = Field(
        ..., ge=0, le=2_000_000, description="Previous payment, Jun (NT$)"
    )
    x22: float = Field(
        ..., ge=0, le=2_000_000, description="Previous payment, May (NT$)"
    )
    x23: float = Field(
        ..., ge=0, le=2_000_000, description="Previous payment, Apr (NT$)"
    )


class PredictRequest(BaseModel):
    features: CreditFeatures
    threshold: float = Field(
        default=0.5, gt=0.0, lt=1.0, description="Approve/reject cut-off"
    )


class PredictResponse(BaseModel):
    probability: float
    decision: bool  # True -> predicted default -> reject
    threshold: float
    model_id: str


class ExplainRequest(BaseModel):
    features: CreditFeatures
    top_n: int = Field(default=10, ge=1, le=23)


class Contribution(BaseModel):
    feature: str
    value: float
    contribution: float  # signed SHAP value for the default class


class ExplainResponse(BaseModel):
    model_id: str
    base_value: float
    contributions: list[Contribution]


class HealthResponse(BaseModel):
    status: str
    model_version: str


class ModelInfoResponse(BaseModel):
    model_id: str
    model_version: str
    decision_threshold: float
    holdout_metrics: dict[str, float]
    feature_names: list[str]
