"""
Central configuration — single source of truth for all pipeline constants.

Every module imports from here instead of hardcoding values.  Changing
a seed, a hyperparameter, or a threshold requires editing exactly one
place.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"
FIGURES_DIR: Path = BASE_DIR / "figures"
SHAP_DIR: Path = BASE_DIR / "outputs" / "shap"
FAIRNESS_DIR: Path = BASE_DIR / "outputs" / "fairness"
IMAGES_DIR: Path = BASE_DIR / "outputs" / "images"

# ── Data snapshot (pinned copy of OpenML 42477, UCI CC BY 4.0) ───────
DATA_SNAPSHOT_PATH: Path = DATA_DIR / "raw" / "uci_credit_default.csv.gz"
DATA_SNAPSHOT_SHA256: str = (
    "782db856685d6aab4a4306109a2e4c42f3805713b4e00f6498b59534361cfee7"
)

# ── Reproducibility ──────────────────────────────────────────────────
SEED: int = 42
TEST_SIZE: float = 0.20
N_SPLITS: int = 5

# ── Evaluation ───────────────────────────────────────────────────────
METRICS: tuple[str, ...] = (
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
)

# ── Model hyper-parameters (shared by training + CV) ─────────────────
LR_PARAMS: dict = {
    "random_state": SEED,
    "max_iter": 2000,
    "class_weight": "balanced",
}

LGBM_PARAMS: dict = {
    "n_estimators": 200,
    "random_state": SEED,
    "class_weight": "balanced",
    "verbose": -1,
}

TABNET_PARAMS: dict = {
    "seed": SEED,
    "verbose": 0,
    "optimizer_params": {"lr": 2e-2},
}
TABNET_FIT_PARAMS: dict = {
    "max_epochs": 100,
    "batch_size": 1024,
    "virtual_batch_size": 128,
}

# ── SHAP ─────────────────────────────────────────────────────────────
SHAP_BACKGROUND_SAMPLES: int = 50
SHAP_GLOBAL_SAMPLES: int = 200
SHAP_FAIRNESS_SAMPLES: int = 500

# ── LIME ─────────────────────────────────────────────────────────────
LIME_NUM_FEATURES: int = 10
LIME_NUM_SAMPLES: int = 3000
LIME_INSTANCES: int = 3

# ── Fairness ─────────────────────────────────────────────────────────
BIAS_THRESHOLD: float = 0.02
DIR_THRESHOLD: float = 0.80

GENDER_MAP: dict[int, str] = {1: "Male", 2: "Female"}
EDUCATION_MAP: dict[int, str] = {
    1: "Grad School",
    2: "University",
    3: "High School",
    4: "Other",
    5: "Other",
    6: "Other",
    0: "Other",
}
SENSITIVE_FEATURES: dict[str, dict] = {
    "x2": GENDER_MAP,
    "x3": EDUCATION_MAP,
}

# ── Plot styling ─────────────────────────────────────────────────────
DPI: int = 300
MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#3498db",
    "lightgbm": "#2ecc71",
    "tabnet": "#e74c3c",
}
MODEL_DISPLAY: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "lightgbm": "LightGBM",
    "tabnet": "TabNet",
}
MODEL_FAMILY: dict[str, str] = {
    "logistic_regression": "Baseline (Linear)",
    "lightgbm": "SOTA (GBDT)",
    "tabnet": "SOTA (Deep)",
}

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "lightgbm", "tabnet")

# ── MLflow experiment tracking / registry ────────────────────────────
MLFLOW_TRACKING_DIR: Path = BASE_DIR / "mlruns"
MLFLOW_EXPERIMENT: str = "credit-risk-xai"
PRODUCTION_MODELS_DIR: Path = MODELS_DIR / "production"
PROMOTION_F1_THRESHOLD: float = 0.50

# ── Approve/reject threshold (fallback when no serving bundle) ───────
DECISION_THRESHOLD: float = 0.50

# ── Serving bundle (src/train_serving.py) ────────────────────────────
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
SERVING_BUNDLE_PATH: Path = ARTIFACTS_DIR / "serving_bundle.joblib"
SERVING_METADATA_PATH: Path = ARTIFACTS_DIR / "metadata.json"
VALIDATION_SIZE: float = 0.20  # fraction of the full dataset

# Business cost assumption: a missed default (FN) costs 5x a wrongly
# declined good customer (FP). Owned by credit risk, not by the model.
COST_FALSE_NEGATIVE: float = 5.0
COST_FALSE_POSITIVE: float = 1.0
