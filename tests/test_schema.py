"""Schema validation tests (src/schema.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from src.schema import validate_dataframe

from tests.conftest import make_synthetic_frame


class TestSchemaAcceptance:
    def test_valid_synthetic_frame_passes(self, synthetic_frame) -> None:
        out = validate_dataframe(synthetic_frame)
        assert len(out) == len(synthetic_frame)

    def test_coercion_floats_to_int_columns(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df["x2"] = df["x2"].astype(float)  # 1.0 / 2.0 -> coerced to int
        out = validate_dataframe(df)
        assert str(out["x2"].dtype).startswith("int")

    def test_unexpected_column_rejected_strict(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df["rogue_col"] = 1
        with pytest.raises(pa.errors.SchemaErrors):
            validate_dataframe(df)


class TestSchemaRejection:
    def test_education_code_out_of_range_rejected(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df.loc[0, "x3"] = 9  # not in {0..6}
        with pytest.raises(pa.errors.SchemaErrors) as excinfo:
            validate_dataframe(df)
        # lazy validation aggregates rather than failing on first error
        assert "x3" in str(excinfo.value)

    def test_negative_payment_amount_rejected(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df.loc[0, "x18"] = -5_000_000  # outside ge=-... / le=... sanity bounds
        with pytest.raises(pa.errors.SchemaErrors):
            validate_dataframe(df)

    def test_extreme_negative_bill_rejected(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df.loc[0, "x12"] = -2_000_000
        with pytest.raises(pa.errors.SchemaErrors):
            validate_dataframe(df)

    def test_binary_target_enforced(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df.loc[0, "default"] = 7
        with pytest.raises(pa.errors.SchemaErrors):
            validate_dataframe(df)

    def test_aggregated_multi_row_report(self, synthetic_frame) -> None:
        df = synthetic_frame.copy()
        df.loc[0, "x3"] = 9
        df.loc[1, "x5"] = 5  # age below 21
        with pytest.raises(pa.errors.SchemaErrors) as excinfo:
            validate_dataframe(df)
        msg = str(excinfo.value)
        assert "x3" in msg and "x5" in msg


class TestSyntheticGenerator:
    def test_deterministic_given_seed(self) -> None:
        a = make_synthetic_frame(100, seed=7)
        b = make_synthetic_frame(100, seed=7)
        pd.testing.assert_frame_equal(a, b)

    def test_both_classes_present(self, synthetic_frame) -> None:
        assert set(synthetic_frame["default"].unique()) == {0, 1}

    def test_signal_is_learnable(self, preprocessed_bundle, tiny_lr) -> None:
        # the x6 -> default relationship must be strong enough to beat chance
        from src.utils import predict

        y_pred, _ = predict(tiny_lr, preprocessed_bundle["X_test"])
        acc = float(np.mean(y_pred == preprocessed_bundle["y_test"].values))
        assert acc > 0.55
