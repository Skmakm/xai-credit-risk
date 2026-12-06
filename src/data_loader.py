import hashlib
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_openml

from src.config import DATA_SNAPSHOT_PATH, DATA_SNAPSHOT_SHA256
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe

warnings.filterwarnings("ignore")

# --------------------------------------------------
# ✅ Project paths (cross-platform safe)
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "figures"

# Pinned, checksummed copy of the dataset (data/raw/). Training, CI and the
# drift job read this by default so they never depend on a third-party
# server being up. OpenML is used only for an explicit refresh.
SNAPSHOT_PATH = DATA_SNAPSHOT_PATH
SNAPSHOT_SHA256 = DATA_SNAPSHOT_SHA256


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_snapshot(data: pd.DataFrame, path: Path = DATA_SNAPSHOT_PATH) -> str:
    """Write a byte-reproducible gzip CSV snapshot; return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data[FEATURE_COLUMNS + [TARGET_COLUMN]].to_csv(
        path, index=False, compression={"method": "gzip", "mtime": 0}
    )
    return file_sha256(path)


class CreditRiskDataLoader:
    def __init__(self) -> None:
        self.data: pd.DataFrame | None = None
        self.target_column: str | None = None
        self.feature_columns: list[str] | None = None

    # --------------------------------------------------
    # DATASETS
    # --------------------------------------------------

    def load_uci_credit_card(self, source: str = "auto") -> pd.DataFrame:
        """Load the UCI Credit Card Default dataset.

        source:
            ``"auto"`` (default) uses the pinned snapshot when present, else
            OpenML; ``"snapshot"`` requires the snapshot; ``"openml"``
            forces a download (use with ``python -m src.data_loader
            --refresh-snapshot``).
        """
        print("Loading UCI Credit Card Default dataset...")

        use_snapshot = source == "snapshot" or (
            source == "auto" and SNAPSHOT_PATH.exists()
        )
        if use_snapshot:
            digest = file_sha256(SNAPSHOT_PATH)
            if digest != SNAPSHOT_SHA256:
                raise ValueError(
                    f"Dataset snapshot checksum mismatch for {SNAPSHOT_PATH}: "
                    f"expected {SNAPSHOT_SHA256}, got {digest}. Refusing to "
                    "train on silently changed data."
                )
            frame = pd.read_csv(SNAPSHOT_PATH)
            X, y = frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]
            print(f"Source: snapshot {SNAPSHOT_PATH.name} (sha256 {digest[:12]})")
        else:
            X, y = fetch_openml(
                "default-of-credit-card-clients",
                version=1,
                as_frame=True,
                return_X_y=True,
            )
            print("Source: OpenML")

        self.data = X.copy()
        self.data["default"] = y.astype(int)

        # Pipeline boundary: enforce the dataset contract before any
        # downstream stage touches the data.
        validate_dataframe(self.data)

        self.target_column = "default"
        self.feature_columns = [c for c in X.columns if c != "default"]

        print("Dataset loaded successfully!")
        print("Shape:", self.data.shape)
        print(
            "Target distribution:",
            self.data[self.target_column].value_counts().to_dict(),
        )

        return self.data

    def load_german_credit(self) -> pd.DataFrame:
        print("Loading German Credit dataset...")

        X, y = fetch_openml("german-credit", version=1, as_frame=True, return_X_y=True)

        self.data = X.copy()
        self.data["credit_risk"] = (y == "2").astype(int)

        self.target_column = "credit_risk"
        self.feature_columns = [c for c in X.columns if c != "credit_risk"]

        print("Dataset loaded successfully!")
        print("Shape:", self.data.shape)

        return self.data

    # --------------------------------------------------
    # EXPLORATION
    # --------------------------------------------------

    def explore_data(self, save_plots: bool = True) -> dict:

        if self.data is None:
            raise ValueError("No data loaded.")

        print("\n" + "=" * 50)
        print("DATA EXPLORATION REPORT")
        print("=" * 50)

        print("Shape:", self.data.shape)
        print("Target:", self.target_column)

        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_column in numerical_cols:
            numerical_cols.remove(self.target_column)

        categorical_cols = self.data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if save_plots:
            self._generate_exploration_plots(numerical_cols, categorical_cols)

        return {
            "shape": self.data.shape,
            "numerical": numerical_cols,
            "categorical": categorical_cols,
        }

    # --------------------------------------------------
    # PLOTS
    # --------------------------------------------------

    def _generate_exploration_plots(
        self, numerical_cols: list[str], categorical_cols: list[str]
    ) -> None:

        if self.data is None:
            raise ValueError("No data loaded.")

        print("Generating exploration plots...")

        plt.style.use("default")

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle("Credit Risk Data Exploration")

        # Target pie
        counts = self.data[self.target_column].value_counts()
        axes[0, 0].pie(counts.values, labels=counts.index, autopct="%1.1f%%")
        axes[0, 0].set_title("Target Distribution")

        # Correlation
        if numerical_cols:
            sns.heatmap(
                self.data[numerical_cols].corr(), cmap="coolwarm", ax=axes[0, 1]
            )
            axes[0, 1].set_title("Correlation Matrix")

        # KDE
        if numerical_cols:
            f = numerical_cols[0]
            sns.kdeplot(data=self.data, x=f, hue=self.target_column, ax=axes[1, 0])
            axes[1, 0].set_title("Feature Distribution")

        # Missing
        missing = self.data.isnull().sum()
        axes[1, 1].bar(range(len(missing)), missing.values)
        axes[1, 1].set_title("Missing Values")

        plt.tight_layout()

        FIGURES_DIR.mkdir(exist_ok=True)
        out = FIGURES_DIR / "data_exploration.png"
        plt.savefig(out, dpi=300, bbox_inches="tight")
        print("Saved:", out)

        plt.close("all")

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    def get_data_summary(self) -> dict:

        if self.data is None or self.feature_columns is None:
            return {}

        return {
            "shape": self.data.shape,
            "target": self.target_column,
            "features": len(self.feature_columns),
        }


def main() -> tuple[CreditRiskDataLoader, pd.DataFrame]:
    FIGURES_DIR.mkdir(exist_ok=True)
    loader = CreditRiskDataLoader()
    data = loader.load_uci_credit_card()
    loader.explore_data()
    return loader, data


if __name__ == "__main__":
    import sys

    if "--refresh-snapshot" in sys.argv:
        fresh = CreditRiskDataLoader().load_uci_credit_card(source="openml")
        digest = write_snapshot(fresh)
        print(f"Wrote {DATA_SNAPSHOT_PATH}; set DATA_SNAPSHOT_SHA256 = {digest!r}")
    else:
        main()
