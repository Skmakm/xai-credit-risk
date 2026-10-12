"""Shared fixtures — synthetic, seeded, network-free test data.

The synthetic frame conforms to the pandera dataset contract (src/schema.py)
so every test runs without OpenML access and without torch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN


def make_synthetic_frame(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate an in-contract credit dataset with a learnable signal.

    ``x6`` (repayment status) carries signal: higher values -> higher
    default probability, mirroring the real dataset's dominant feature.
    """
    rng = np.random.default_rng(seed)

    x1 = rng.uniform(10_000, 800_000, n_rows).round(0)
    x2 = rng.choice([1, 2], n_rows)
    x3 = rng.choice([0, 1, 2, 3, 4], n_rows, p=[0.01, 0.25, 0.47, 0.22, 0.05])
    x4 = rng.choice([0, 1, 2, 3], n_rows, p=[0.005, 0.53, 0.45, 0.015])
    x5 = rng.integers(21, 70, n_rows)

    # Repayment status: mostly current (<=0), some delayed
    pay = rng.choice([-2, -1, 0, 1, 2, 3], n_rows, p=[0.1, 0.2, 0.5, 0.1, 0.07, 0.03])
    pay_cols = {f"x{i}": pay + rng.integers(-1, 2, n_rows) for i in range(6, 12)}
    for col in pay_cols.values():  # clip back into contract range
        np.clip(col, -2, 9, out=col)

    bill = rng.uniform(-50_000, 400_000, n_rows).round(0)
    bill_cols = {
        f"x{i}": (bill + rng.normal(0, 5_000, n_rows)).round(0) for i in range(12, 18)
    }
    amt = rng.uniform(0, 60_000, n_rows).round(0)
    amt_cols = {
        f"x{i}": (amt + rng.normal(0, 2_000, n_rows)).clip(0).round(0)
        for i in range(18, 24)
    }

    logit = -1.5 + 0.8 * pay
    prob = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "x5": x5,
            **pay_cols,
            **bill_cols,
            **amt_cols,
            TARGET_COLUMN: default,
        }
    )[FEATURE_COLUMNS + [TARGET_COLUMN]]
    return df


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    return make_synthetic_frame(500, seed=42)


@pytest.fixture(scope="session")
def preprocessed_bundle(synthetic_frame: pd.DataFrame) -> dict:
    """Scaled train/test split from the synthetic frame (no leakage)."""
    from src.preprocessor import CreditRiskPreprocessor

    pre = CreditRiskPreprocessor("standard")
    pre.target_column = TARGET_COLUMN
    X_train, X_test, y_train, y_test = pre.split_data_transformed(
        synthetic_frame, test_size=0.2, random_state=42
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": pre,
    }


@pytest.fixture()
def tiny_lr(preprocessed_bundle: dict):
    """Fast-fitting LogisticRegression suitable for unit tests."""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(max_iter=50, class_weight="balanced")
    model.fit(preprocessed_bundle["X_train"], preprocessed_bundle["y_train"])
    return model
