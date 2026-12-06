"""
Data drift monitoring — Evidently report comparing reference vs. current
feature distributions.

Reproduces the exact stratified train/test split used everywhere else
(seed 42), samples both sides, and writes an HTML drift report:

    reports/drift_report.html

Usage::

    python -m src.drift_report        # or: make drift
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import BASE_DIR, SEED, TEST_SIZE
from src.data_loader import CreditRiskDataLoader
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN

REPORTS_DIR: Path = BASE_DIR / "reports"
DRIFT_SAMPLE_ROWS: int = 2_000


def _load_split_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the canonical split on raw (unscaled) data."""
    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    return X_train, X_test


def generate_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    out_path: Path = REPORTS_DIR / "drift_report.html",
) -> Path:
    """Run the Evidently DataDrift preset and persist an HTML report."""
    try:  # evidently >= 0.7 keeps the classic API under evidently.legacy
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.report import Report
    except ImportError:  # evidently < 0.7
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_path))
    return out_path


def main() -> Path:
    X_train, X_test = _load_split_frames()

    reference = X_train.sample(
        n=min(DRIFT_SAMPLE_ROWS, len(X_train)), random_state=SEED
    )
    current = X_test.sample(n=min(DRIFT_SAMPLE_ROWS, len(X_test)), random_state=SEED)

    out = generate_drift_report(reference, current)
    print(f"Drift report saved -> {out}")
    return out


if __name__ == "__main__":
    main()
