"""Pydantic v2 request/response contracts for the scoring API."""

from __future__ import annotations

from typing import Any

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
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Reject cut-off; defaults to the model's cost-optimal threshold",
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


# ════════════════════════════════════════════════════════════════════
# v1 — human-readable contract (see api/features.py for the mapping)
# ════════════════════════════════════════════════════════════════════

REPAY_DOC = (
    "Repayment status: -2=no consumption, -1=paid in full, 0=revolving, "
    "1..9=months of payment delay"
)

EXAMPLE_APPLICANT: dict[str, Any] = {
    "credit_limit": 200000,
    "sex": 2,
    "education": 2,
    "marital_status": 1,
    "age": 34,
    **{f"repay_status_{m}": 0 for m in ("sep", "aug", "jul", "jun", "may", "apr")},
    "bill_amount_sep": 39000,
    "bill_amount_aug": 38000,
    "bill_amount_jul": 37000,
    "bill_amount_jun": 36000,
    "bill_amount_may": 35000,
    "bill_amount_apr": 34000,
    "paid_amount_sep": 2000,
    "paid_amount_aug": 2000,
    "paid_amount_jul": 1500,
    "paid_amount_jun": 1000,
    "paid_amount_may": 1000,
    "paid_amount_apr": 1000,
}


class Applicant(BaseModel):
    """One credit-card customer, in business terms (raw, unscaled values)."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": dict(EXAMPLE_APPLICANT)}
    )

    credit_limit: float = Field(
        ..., ge=10_000, le=2_000_000, description="Credit limit (NT$)"
    )
    sex: int = Field(..., ge=1, le=2, description="1=male, 2=female (monitoring only)")
    education: int = Field(
        ...,
        ge=0,
        le=6,
        description="1=graduate school, 2=university, 3=high school, 0/4-6=other",
    )
    marital_status: int = Field(
        ..., ge=0, le=3, description="1=married, 2=single, 0/3=other"
    )
    age: int = Field(..., ge=21, le=100, description="Age in years")
    repay_status_sep: int = Field(..., ge=-2, le=9, description=REPAY_DOC)
    repay_status_aug: int = Field(..., ge=-2, le=9, description=REPAY_DOC)
    repay_status_jul: int = Field(..., ge=-2, le=9, description=REPAY_DOC)
    repay_status_jun: int = Field(..., ge=-2, le=9, description=REPAY_DOC)
    repay_status_may: int = Field(..., ge=-2, le=9, description=REPAY_DOC)
    repay_status_apr: int = Field(..., ge=-2, le=9, description=REPAY_DOC)
    bill_amount_sep: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Sep (NT$)"
    )
    bill_amount_aug: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Aug (NT$)"
    )
    bill_amount_jul: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Jul (NT$)"
    )
    bill_amount_jun: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Jun (NT$)"
    )
    bill_amount_may: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, May (NT$)"
    )
    bill_amount_apr: float = Field(
        ..., ge=-1_000_000, le=2_000_000, description="Bill statement, Apr (NT$)"
    )
    paid_amount_sep: float = Field(
        ..., ge=0, le=2_000_000, description="Amount paid, Sep (NT$)"
    )
    paid_amount_aug: float = Field(
        ..., ge=0, le=2_000_000, description="Amount paid, Aug (NT$)"
    )
    paid_amount_jul: float = Field(
        ..., ge=0, le=2_000_000, description="Amount paid, Jul (NT$)"
    )
    paid_amount_jun: float = Field(
        ..., ge=0, le=2_000_000, description="Amount paid, Jun (NT$)"
    )
    paid_amount_may: float = Field(
        ..., ge=0, le=2_000_000, description="Amount paid, May (NT$)"
    )
    paid_amount_apr: float = Field(
        ..., ge=0, le=2_000_000, description="Amount paid, Apr (NT$)"
    )


class ScoreRequest(BaseModel):
    applicant: Applicant
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Override the reject cut-off (default: model's cost-optimal threshold)",
    )


class BatchScoreRequest(BaseModel):
    applicants: list[Applicant] = Field(..., min_length=1)
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)


class ScoreResult(BaseModel):
    probability_of_default: float = Field(
        ..., description="Calibrated P(default next month)"
    )
    decision: str = Field(..., description="approve | reject")
    risk_band: str = Field(..., description="low | medium | high")
    threshold: float


class ScoreResponse(ScoreResult):
    model_version: str
    request_id: str


class BatchScoreResponse(BaseModel):
    model_version: str
    request_id: str
    count: int
    results: list[ScoreResult]


class Reason(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float = Field(
        ..., description="Signed SHAP value (log-odds); >0 raises risk"
    )
    direction: str = Field(..., description="increases_risk | decreases_risk")


class ExplainV1Request(ScoreRequest):
    top_n: int = Field(default=5, ge=1, le=23)


class ExplainV1Response(ScoreResponse):
    base_value: float = Field(..., description="Model's average log-odds output")
    reasons: list[Reason]
    adverse_action_reasons: list[str] = Field(
        ...,
        description="Top risk-increasing, non-protected factors (for decline notices)",
    )


class ModelInfoV1(BaseModel):
    model_id: str
    model_version: str
    decision_threshold: float
    cost_ratio_fn_to_fp: float | None
    test_metrics: dict[str, float]
    fairness: dict
    features: dict[str, str]
    trained_at: str | None
