import time
import os
from flask import Blueprint, jsonify
from app.services.model_registry import get_model_registry

health_bp = Blueprint("health", __name__)
START_TIME = time.time()


@health_bp.route("/health")
def health():
    registry = get_model_registry()
    return jsonify({
        "status": "ok" if registry.is_ready() else "degraded",
        "model_loaded": registry.is_ready(),
        "model_version": registry.get_version(),
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "version": os.getenv("APP_VERSION", "local"),
    })
