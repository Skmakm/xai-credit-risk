"""
Data Preprocessing and Feature Engineering Pipeline — Cross-platform fixed
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------
# ✅ Cross-platform paths
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"  # created on demand: importing must not write


# ==================================================
# PREPROCESSOR
# ==================================================


class CreditRiskPreprocessor:
    def __init__(self, scaler_type: str = "standard") -> None:
        self.scaler_type = scaler_type
        self.preprocessor: ColumnTransformer | None = None
        self.feature_columns: list[str] | None = None
        self.target_column: str | None = None
        self.numerical_features: list[str] = []
        self.categorical_features: list[str] = []

    def _get_scaler(self) -> object:
        return {
            "standard": StandardScaler(),
            "robust": RobustScaler(),
            "minmax": MinMaxScaler(),
        }.get(self.scaler_type, StandardScaler())

    # --------------------------------------------------

    def fit(self, X: pd.DataFrame) -> None:

        self.numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()

        self.categorical_features = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        transformer = ColumnTransformer(
            [("num", self._get_scaler(), self.numerical_features)],
            remainder="passthrough",
        )

        self.preprocessor = transformer.fit(X)

    # --------------------------------------------------

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.preprocessor is None:
            raise RuntimeError("Preprocessor not fitted — call fit() first.")

        Xt = self.preprocessor.transform(X)
        cols = self.numerical_features + self.categorical_features
        return pd.DataFrame(Xt, columns=cols, index=X.index)

    # --------------------------------------------------

    def split_data_transformed(
        self,
        data: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:

        if self.target_column is None:
            raise ValueError("target_column must be set")

        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        print("Data split completed:")
        print("Training:", len(X_train))
        print("Test:", len(X_test))

        # ✅ Fit ONLY on train (no leakage)
        self.fit(X_train)

        return (self.transform(X_train), self.transform(X_test), y_train, y_test)


def main() -> CreditRiskPreprocessor:

    from src.data_loader import CreditRiskDataLoader

    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()

    pre = CreditRiskPreprocessor("standard")
    pre.target_column = "default"

    X_train, X_test, y_train, y_test = pre.split_data_transformed(data)

    bundle = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }

    DATA_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, DATA_DIR / "preprocessed_data.pkl")
    joblib.dump(pre, DATA_DIR / "preprocessor.pkl")

    print("Saved preprocessed data + preprocessor")

    return pre


if __name__ == "__main__":
    main()
