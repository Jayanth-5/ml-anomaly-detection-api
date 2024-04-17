"""
Model registry: wraps MLflow to manage model versions, loading, and rollback.

Design decisions:
  - MLflow is used over a custom registry because it gives us experiment tracking,
    artifact storage, and a promotion workflow (None → Staging → Production) out of the box.
  - Models are loaded into memory at startup and cached. Reload happens on version
    promotion without a service restart — the /api/model/reload endpoint triggers it.
  - We store a 'fallback_version' in the registry so rollback is one API call,
    not a redeployment.

Limitation: MLflow's model serving is not used here because we need the Flask API
to handle custom pre/post-processing (feature engineering, drift detection).
Using MLflow just as a registry + experiment store.
"""

import os
import threading
import joblib
import mlflow
import mlflow.sklearn
import structlog
from typing import Optional, Tuple

logger = structlog.get_logger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_NAME = "apm-anomaly-detector"


class ModelRegistry:
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        mlflow.set_tracking_uri(MLFLOW_URI)
        self._model = None
        self._version = None
        self._metadata = {}

    @classmethod
    def get_instance(cls) -> "ModelRegistry":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def load_production_model(self) -> bool:
        """
        Load the current Production-stage model from MLflow registry.
        Falls back to a local pkl file if MLflow is unavailable (dev mode).
        Thread-safe: uses a lock to prevent concurrent reloads during inference.
        """
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])

            if not versions:
                logger.warning("no_production_model_in_registry", model_name=MODEL_NAME)
                return self._load_local_fallback()

            mv = versions[0]
            model_uri = f"models:/{MODEL_NAME}/Production"

            with self._lock:
                self._model = mlflow.sklearn.load_model(model_uri)
                self._version = mv.version
                self._metadata = {
                    "version": mv.version,
                    "run_id": mv.run_id,
                    "registered_at": mv.creation_timestamp,
                    "description": mv.description or "",
                }

            logger.info("model_loaded", version=mv.version, run_id=mv.run_id)
            return True

        except Exception as e:
            logger.error("model_load_failed", error=str(e))
            return self._load_local_fallback()

    def _load_local_fallback(self) -> bool:
        """Load from local pkl — used in development and when MLflow is unreachable."""
        local_path = os.getenv("MODEL_PATH", "models/anomaly_model.pkl")
        if not os.path.exists(local_path):
            logger.error("local_model_not_found", path=local_path)
            return False
        try:
            with self._lock:
                self._model = joblib.load(local_path)
                self._version = "local"
                self._metadata = {"version": "local", "source": local_path}
            logger.info("local_model_loaded", path=local_path)
            return True
        except Exception as e:
            logger.error("local_model_load_failed", error=str(e))
            return False

    def get_model(self):
        """Return the loaded model pipeline. None if not yet loaded."""
        return self._model

    def get_version(self) -> Optional[str]:
        return self._version

    def get_metadata(self) -> dict:
        return self._metadata.copy()

    def rollback_to_staging(self) -> bool:
        """
        Promote Staging model to Production, demoting current Production.
        Used when a production model is behaving poorly post-deployment.
        """
        try:
            client = mlflow.tracking.MlflowClient()
            staging = client.get_latest_versions(MODEL_NAME, stages=["Staging"])
            if not staging:
                logger.error("no_staging_model_for_rollback")
                return False

            mv = staging[0]
            client.transition_model_version_stage(
                name=MODEL_NAME,
                version=mv.version,
                stage="Production",
                archive_existing_versions=True,
            )
            logger.info("model_rolled_back", new_version=mv.version)
            return self.load_production_model()

        except Exception as e:
            logger.error("rollback_failed", error=str(e))
            return False

    def is_ready(self) -> bool:
        return self._model is not None


def get_model_registry() -> ModelRegistry:
    return ModelRegistry.get_instance()
