"""Human-readable feature names for the public v1 API.

The model is trained on the OpenML column names ``x1``..``x23``. Clients
should not have to know that, so v1 speaks business names and this module is
the single mapping between the two vocabularies.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.schema import FEATURE_COLUMNS

MONTHS = ("sep", "aug", "jul", "jun", "may", "apr")

# Readable name -> (model column, label shown in explanations)
FEATURE_SPEC: dict[str, tuple[str, str]] = {
    "credit_limit": ("x1", "Credit limit"),
    "sex": ("x2", "Sex"),
    "education": ("x3", "Education"),
    "marital_status": ("x4", "Marital status"),
    "age": ("x5", "Age"),
    **{
        f"repay_status_{m}": (f"x{6 + i}", f"Repayment status ({m.title()})")
        for i, m in enumerate(MONTHS)
    },
    **{
        f"bill_amount_{m}": (f"x{12 + i}", f"Bill amount ({m.title()})")
        for i, m in enumerate(MONTHS)
    },
    **{
        f"paid_amount_{m}": (f"x{18 + i}", f"Amount paid ({m.title()})")
        for i, m in enumerate(MONTHS)
    },
}

READABLE_TO_MODEL: dict[str, str] = {k: v[0] for k, v in FEATURE_SPEC.items()}
MODEL_TO_READABLE: dict[str, str] = {v[0]: k for k, v in FEATURE_SPEC.items()}
LABELS: dict[str, str] = {v[0]: v[1] for v in FEATURE_SPEC.values()}

# Attributes that must never be cited as a reason for declining credit
# (e.g. US ECOA / Regulation B adverse-action notices).
PROTECTED_MODEL_COLUMNS: frozenset[str] = frozenset({"x2", "x3", "x4", "x5"})

assert sorted(READABLE_TO_MODEL.values(), key=lambda c: int(c[1:])) == FEATURE_COLUMNS


def to_model_columns(readable: Mapping[str, Any]) -> dict[str, Any]:
    return {READABLE_TO_MODEL[k]: v for k, v in readable.items()}
