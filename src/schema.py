"""
Dataset contract — pandera schema for the UCI Credit Card Default dataset.

The schema is enforced at two boundaries:
  * pipeline boundary  — ``src.data_loader`` validates every freshly loaded frame
  * serving boundary   — the FastAPI service validates assembled request frames

Any violation aborts before model code runs, with a lazily aggregated error
report naming every offending row and column.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera import Field
from pandera.typing import DataFrame

TARGET_COLUMN = "default"
FEATURE_COLUMNS = [f"x{i}" for i in range(1, 24)]


class CreditRiskSchema(pa.DataFrameModel):
    """23 features (x1–x23) + binary default target."""

    # Demographics
    x1: float = Field(ge=10_000, le=2_000_000)  # credit limit (NT$)
    x2: int = Field(isin=[1, 2])  # gender: 1 = male, 2 = female
    x3: int = Field(ge=0, le=6)  # education: 0..6
    x4: int = Field(ge=0, le=3)  # marital status: 0..3
    x5: int = Field(ge=21, le=100)  # age (years)

    # Repayment status (PAY_0..PAY_6): -2..9
    x6: int = Field(ge=-2, le=9)
    x7: int = Field(ge=-2, le=9)
    x8: int = Field(ge=-2, le=9)
    x9: int = Field(ge=-2, le=9)
    x10: int = Field(ge=-2, le=9)
    x11: int = Field(ge=-2, le=9)

    # Bill statement amounts (NT$): negative credit balances are legitimate,
    # but extreme magnitudes indicate corruption
    x12: float = Field(ge=-1_000_000, le=2_000_000)
    x13: float = Field(ge=-1_000_000, le=2_000_000)
    x14: float = Field(ge=-1_000_000, le=2_000_000)
    x15: float = Field(ge=-1_000_000, le=2_000_000)
    x16: float = Field(ge=-1_000_000, le=2_000_000)
    x17: float = Field(ge=-1_000_000, le=2_000_000)

    # Previous payment amounts (NT$): non-negative
    x18: float = Field(ge=0, le=2_000_000)
    x19: float = Field(ge=0, le=2_000_000)
    x20: float = Field(ge=0, le=2_000_000)
    x21: float = Field(ge=0, le=2_000_000)
    x22: float = Field(ge=0, le=2_000_000)
    x23: float = Field(ge=0, le=2_000_000)

    # Target
    default: int = Field(isin=[0, 1])

    class Config:
        strict = True  # reject unexpected columns
        coerce = True


class ServingSchema(CreditRiskSchema):
    """Serving-boundary contract: the 23 features, target optional."""

    default: int = Field(isin=[0, 1], required=False)


def validate_dataframe(df: object) -> DataFrame[CreditRiskSchema]:
    """Validate *df* against the dataset contract.

    Raises
    ------
    pa.errors.SchemaErrors
        Aggregated report of every violated check (lazy validation).
    """
    return CreditRiskSchema.validate(df, lazy=True)


def validate_features(df: object) -> pd.DataFrame:
    """Validate a features-only frame (serving boundary, no target column)."""
    return ServingSchema.validate(df, lazy=True)


__all__ = [
    "CreditRiskSchema",
    "ServingSchema",
    "validate_dataframe",
    "validate_features",
    "TARGET_COLUMN",
    "FEATURE_COLUMNS",
]
