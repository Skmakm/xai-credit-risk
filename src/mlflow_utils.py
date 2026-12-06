"""MLflow experiment tracking + model promotion.

Every training run logs params (from ``src.config``), the five metrics,
the serialised model artefact, and reproducibility tags (git hash, seed,
dataset size).  Promotion copies a run's artefact to ``models/production/``
and refuses runs below the configured F1 threshold.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# MLflow >= 3 gates the file-based backend behind an explicit opt-out;
# we deliberately use the file store for zero-ops local tracking.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from src.config import (
    LGBM_PARAMS,
    LR_PARAMS,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_DIR,
    PRODUCTION_MODELS_DIR,
    PROMOTION_F1_THRESHOLD,
    SEED,
    TABNET_PARAMS,
)

MODEL_PARAMS: dict[str, dict] = {
    "logistic_regression": LR_PARAMS,
    "lightgbm": LGBM_PARAMS,
    "tabnet": TABNET_PARAMS,
}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "unknown"


def log_model_run(
    model_name: str,
    metrics: dict[str, Any],
    artifact_path: Path,
    dataset_size: int | None = None,
    tracking_uri: Path | str | None = None,
    stage_list: list[str] | None = None,
) -> str:
    """Log one trained model to MLflow; return the run ID."""
    import mlflow

    mlflow.set_tracking_uri(
        str(tracking_uri if tracking_uri is not None else MLFLOW_TRACKING_DIR)
    )
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    params = {
        k: json.dumps(v) if isinstance(v, dict) else v
        for k, v in MODEL_PARAMS[model_name].items()
    }
    tags = {
        "git_commit": _git_commit(),
        "seed": str(SEED),
        "model": model_name,
        "stage": "training",
    }
    if dataset_size is not None:
        tags["dataset_size"] = str(dataset_size)
    if stage_list:
        tags["pipeline_stages"] = ",".join(stage_list)

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(
            {k.lower().replace("-", "_"): float(v) for k, v in metrics.items()}
        )
        mlflow.set_tags(tags)
        if artifact_path.exists():
            mlflow.log_artifact(str(artifact_path), artifact_path="models")
    return run.info.run_id


def promote_run(
    run_id: str,
    tracking_uri: Path | str | None = None,
    production_dir: Path | None = None,
    threshold: float = PROMOTION_F1_THRESHOLD,
) -> Path:
    """Promote an MLflow run's model artefact to production.

    Raises
    ------
    SystemExit(1)
        If the run's F1 metric is below *threshold* or the artefact
        cannot be located.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = str(tracking_uri if tracking_uri is not None else MLFLOW_TRACKING_DIR)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    f1 = run.data.metrics.get("f1_score")

    if f1 is None or f1 < threshold:
        print(
            f"REFUSED: run {run_id[:8]} F1={f1} "
            f"does not meet promotion threshold {threshold}"
        )
        raise SystemExit(1)

    artifacts = [
        a.path
        for a in client.list_artifacts(run_id, "models")
        if a.path.endswith(".pkl")
    ]
    if not artifacts:
        print(f"REFUSED: run {run_id[:8]} has no model artefact")
        raise SystemExit(1)

    src = client.download_artifacts(run_id, artifacts[0])
    dest_dir = production_dir if production_dir is not None else PRODUCTION_MODELS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(artifacts[0]).name
    shutil.copy2(src, dest)

    metadata = {
        "run_id": run_id,
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "f1_score": f1,
        "threshold": threshold,
        "git_commit": run.data.tags.get("git_commit", "unknown"),
        "artifact": str(dest),
    }
    (dest_dir / "promotion_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Promoted run {run_id[:8]} (F1={f1:.4f}) -> {dest}")
    return dest


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Promote an MLflow run to models/production/"
    )
    parser.add_argument("run_id", help="MLflow run ID to promote")
    parser.add_argument("--threshold", type=float, default=PROMOTION_F1_THRESHOLD)
    args = parser.parse_args()
    promote_run(args.run_id, threshold=args.threshold)


if __name__ == "__main__":
    main()
