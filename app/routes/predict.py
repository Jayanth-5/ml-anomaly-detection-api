import time
import structlog
from flask import Blueprint, request, jsonify
from pydantic import BaseModel, field_validator, ValidationError
from typing import List, Optional, Dict, Any

from app.services.feature_engineering import (
    compute_features, features_to_dict, validate_feature_vector, FEATURE_NAMES
)
from app.services.model_registry import get_model_registry
from app.repositories.prediction_repository import record_prediction

logger = structlog.get_logger(__name__)
predict_bp = Blueprint("predict", __name__)


class RawMetricsInput(BaseModel):
    service_id: Optional[str] = None
    metrics: Dict[str, Any]

    @field_validator("metrics")
    @classmethod
    def metrics_not_empty(cls, v):
        if not v:
            raise ValueError("metrics dict must not be empty")
        return v


class BatchRawMetricsInput(BaseModel):
    records: List[RawMetricsInput]

    @field_validator("records")
    @classmethod
    def records_not_empty(cls, v):
        if not v:
            raise ValueError("records list must not be empty")
        if len(v) > 500:
            raise ValueError("batch size cannot exceed 500 records")
        return v


def _run_prediction(metrics: dict, model) -> dict:
    """Core prediction logic shared by single and batch endpoints."""
    feature_vector = compute_features(metrics)

    if not validate_feature_vector(feature_vector):
        raise ValueError("Feature vector failed validation — check input metrics")

    prediction = model.predict(feature_vector)
    score = model.decision_function(feature_vector)

    is_anomaly = bool(prediction[0] == -1)
    anomaly_score = float(score[0])
    # Normalize score to 0-1 confidence: negative scores = anomaly territory
    # decision_function returns negative for anomalies, so we flip and clip
    confidence = round(min(abs(anomaly_score), 1.0), 4)

    features_dict = features_to_dict(feature_vector)

    # Identify top contributing factors for anomalies
    risk_factors = None
    if is_anomaly:
        from app.services.model_registry import get_model_registry
        baseline = {
            "error_rate_pct": 0.8, "p99_latency_ms": 285.0, "latency_skew": 5.8,
            "cpu_utilization_pct": 38.0, "memory_utilization_pct": 61.0,
        }
        risk_factors = {
            k: round(v, 2) for k, v in features_dict.items()
            if k in baseline and abs(v - baseline[k]) / max(baseline[k], 1) > 0.5
        }

    return {
        "is_anomaly": is_anomaly,
        "anomaly_score": round(anomaly_score, 6),
        "confidence": confidence,
        "label": "ANOMALY" if is_anomaly else "NORMAL",
        "features": features_dict,
        "risk_factors": risk_factors,
    }


@predict_bp.route("/predict", methods=["POST"])
def predict():
    """
    Single service prediction endpoint.

    Accepts raw APM telemetry and returns anomaly classification.
    Prediction is persisted asynchronously — failure to persist does not
    affect the response. Latency target: p99 < 50ms (model inference ~5ms,
    feature engineering ~2ms, network + serialization ~15ms).
    """
    registry = get_model_registry()
    if not registry.is_ready():
        return jsonify({"error": "Model not available — check /health for status"}), 503

    try:
        payload = RawMetricsInput(**request.get_json(force=True))
    except (ValidationError, TypeError) as e:
        return jsonify({"error": "Invalid request", "details": str(e)}), 400

    model = registry.get_model()
    start = time.monotonic()

    try:
        result = _run_prediction(payload.metrics, model)
    except ValueError as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:
        logger.error("prediction_error", error=str(e))
        return jsonify({"error": "Prediction failed"}), 500

    latency_ms = int((time.monotonic() - start) * 1000)

    # Fire-and-forget persistence — don't await
    record_prediction(
        service_id=payload.service_id,
        model_version=registry.get_version() or "unknown",
        is_anomaly=result["is_anomaly"],
        anomaly_score=result["anomaly_score"],
        confidence=result["confidence"],
        features=result["features"],
        risk_factors=result.get("risk_factors"),
        latency_ms=latency_ms,
    )

    result["model_version"] = registry.get_version()
    result["latency_ms"] = latency_ms

    return jsonify(result), 200


@predict_bp.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction: up to 500 records per call.

    Designed for the batch inference pipeline that processes historical
    telemetry snapshots during model evaluation and backfills.
    Not intended for real-time use — use the single endpoint for live alerts.
    """
    registry = get_model_registry()
    if not registry.is_ready():
        return jsonify({"error": "Model not available"}), 503

    try:
        payload = BatchRawMetricsInput(**request.get_json(force=True))
    except (ValidationError, TypeError) as e:
        return jsonify({"error": "Invalid request", "details": str(e)}), 400

    model = registry.get_model()
    results = []
    errors = []
    start = time.monotonic()

    for i, record in enumerate(payload.records):
        try:
            result = _run_prediction(record.metrics, model)
            result["index"] = i
            result["service_id"] = record.service_id
            results.append(result)
        except Exception as e:
            errors.append({"index": i, "service_id": record.service_id, "error": str(e)})

    total_ms = int((time.monotonic() - start) * 1000)
    anomaly_count = sum(1 for r in results if r.get("is_anomaly"))

    return jsonify({
        "processed": len(results),
        "errors": len(errors),
        "anomalies_detected": anomaly_count,
        "anomaly_rate": round(anomaly_count / max(len(results), 1), 4),
        "total_latency_ms": total_ms,
        "model_version": registry.get_version(),
        "results": results,
        "error_details": errors if errors else None,
    }), 200
