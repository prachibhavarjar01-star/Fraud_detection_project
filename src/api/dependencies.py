# ============================================================
# FASTAPI DEPENDENCIES
# Loads FraudPredictor only once at application startup
# ============================================================

import logging
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, status

from src.features.fraud_predictor import FraudPredictor


logger = logging.getLogger(__name__)

_predictor: Optional[FraudPredictor] = None


def get_project_root() -> Path:
    """
    Return the project root directory.

    dependencies.py is located at:
    project_root/src/api/dependencies.py
    """

    return Path(__file__).resolve().parents[2]


def get_artifacts_dir() -> Path:
    """
    Return:
    project_root/models/artifacts/production
    """

    return (
        get_project_root()
        / "models"
        / "artifacts"
        / "production"
    )


def load_predictor(
    artifacts_dir: Optional[Path] = None
) -> FraudPredictor:
    """
    Create FraudPredictor from the production artifact directory.

    This does not load predictor.pkl. FraudPredictor itself loads:
    - model.pkl
    - frequency_maps.pkl
    - feature_cols.json
    - model_metadata.json
    """

    global _predictor

    if artifacts_dir is None:
        artifacts_dir = get_artifacts_dir()

    artifacts_dir = Path(
        artifacts_dir
    ).resolve()

    logger.info(
        "Loading FraudPredictor from: %s",
        artifacts_dir
    )

    if not artifacts_dir.exists():
        raise FileNotFoundError(
            "Production artifact directory was not found:\n"
            f"{artifacts_dir}"
        )

    required_files = [
        "model.pkl",
        "frequency_maps.pkl",
        "feature_cols.json",
        "model_metadata.json",
    ]

    missing_files = [
        filename
        for filename in required_files
        if not (
            artifacts_dir / filename
        ).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing production artifacts: "
            f"{missing_files}\n"
            f"Directory: {artifacts_dir}"
        )

    _predictor = FraudPredictor(
        artifacts_dir
    )

    logger.info(
        "FraudPredictor loaded successfully."
    )

    return _predictor


def get_predictor() -> FraudPredictor:
    """
    FastAPI dependency used inside endpoints.
    """

    if _predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "FraudPredictor has not been loaded. "
                "The API is not ready."
            ),
        )

    return _predictor


def predictor_is_loaded() -> bool:
    """
    Check whether the predictor is available.
    """

    return _predictor is not None


def clear_predictor() -> None:
    """
    Remove predictor during application shutdown.
    """

    global _predictor

    _predictor = None

    logger.info(
        "FraudPredictor cleared from memory."
    )
