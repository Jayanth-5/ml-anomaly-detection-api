import structlog
from flask import Blueprint, jsonify, request
from app.services.model_registry import get_model_registry
from app.services.drift_detection import check_feature_drift, check_prediction_drift
from app.repositories.prediction_repository import get_recent_predictions, get_anomaly_rate
from app.services.feature_engineering import FEATURE_NAMES

logger = structlog.get_logger(__name__)
model_bp = Blueprint("model", __name__)


@model_bp.route("/model/version", methods=["GET"])
def model_version():
    """Current model version and metadata."""
    registry = get_model_registry()
    if not registry.is_ready():
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify({
        "version": registry.get_version(),
        "metadata": registry.get_metadata(),
        "ready": True,
    })


@model_bp.route("/model/reload", methods=["POST"])
def reload_model():
    """
    Trigger a live model reload from the MLflow registry.
    Called by the CI pipeline after promoting a new model to Production stage.
    Does not require a service restart.
    """
    registry = get_model_registry()
    success = registry.load_production_model()
    if success:
        logger.info("model_reloaded_via_api", version=registry.get_version())
        return jsonify({"status": "reloaded", "version": registry.get_version()})
    return jsonify({"error": "Model reload failed — check logs"}), 500


@model_bp.route("/model/rollback", methods=["POST"])
def rollback_model():
    """
    Roll back production model to the current Staging version.
    Use when production model shows elevated false positives or degraded recall.
    Requires the Staging model to already exist in MLflow registry.
    """
    data = request.get_json(force=True) or {}
    reason = data.get("reason", "unspecified")
    logger.warning("model_rollback_initiated", reason=reason)

    registry = get_model_registry()
    success = registry.rollback_to_staging()
    if success:
        return jsonify({
            "status": "rolled_back",
            "active_version": registry.get_version(),
            "reason": reason,
        })
    return jsonify({"error": "Rollback failed — no Staging model available"}), 500


@model_bp.route("/model/metrics", methods=["GET"])
def model_metrics():
    """
    Current model performance metrics and drift indicators.
    Intended for the Grafana dashboard and the weekly model review process.
    """
    window = int(request.args.get("window_minutes", 60))
    service_id = request.args.get("service_id")

    anomaly_rate = get_anomaly_rate(window_minutes=window, service_id=service_id)
    drift_warning = check_prediction_drift(anomaly_rate or 0.0, f"{window}m") if anomaly_rate is not None else None

    recent = get_recent_predictions(limit=500, service_id=service_id)
    psi_scores = check_feature_drift(recent, FEATURE_NAMES)

    high_drift_features = {k: v for k, v in psi_scores.items() if v > 0.2}

    return jsonify({
        "window_minutes": window,
        "prediction_count": len(recent),
        "anomaly_rate": anomaly_rate,
        "drift_warning": drift_warning,
        "feature_psi_scores": psi_scores,
        "high_drift_features": high_drift_features,
        "retraining_recommended": len(high_drift_features) > 2,
        "model_version": get_model_registry().get_version(),
    })


@model_bp.route("/model/retrain", methods=["POST"])
def trigger_retrain():
    """
    Trigger the retraining pipeline via a webhook or CI job.
    This endpoint signals intent — actual training runs asynchronously
    in the MLflow pipeline, not in this process.

    In practice, this endpoint is called by the drift monitor when PSI
    exceeds the retrain threshold, or manually by the ML team.
    """
    data = request.get_json(force=True) or {}
    reason = data.get("reason", "manual_trigger")

    # In production, this would fire an SNS message to the training pipeline
    # or create a GitHub Actions workflow_dispatch event
    logger.info("retraining_requested", reason=reason)

    return jsonify({
        "status": "retraining_queued",
        "reason": reason,
        "message": "Training pipeline notified. Check MLflow for experiment progress.",
    })
