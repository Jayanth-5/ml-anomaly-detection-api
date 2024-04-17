"""
Drift detection: monitors feature distributions and prediction volume
to catch model degradation before it impacts alert quality.

Two types of drift we monitor:

1. Data drift: input feature distributions shift from training baseline.
   Method: Population Stability Index (PSI) per feature.
   PSI > 0.2 triggers a Slack alert. PSI > 0.25 triggers retraining.
   Why PSI over KS test: PSI gives a single scalar per feature that
   maps directly to "how different is production vs training" — easier
   to threshold and explain to non-ML stakeholders.

2. Prediction drift: anomaly rate in production diverges from training baseline.
   Normal range: 1-8% anomaly rate. Sustained >15% likely means real incident
   OR model is crying wolf. Sustained <0.5% likely means model is too conservative.

We persist drift metrics to PostgreSQL so we can plot them in Grafana
and trigger retraining workflows from the CI pipeline.
"""

import numpy as np
import os
import structlog
from typing import Dict, List, Optional
from datetime import datetime, timezone

logger = structlog.get_logger(__name__)

# Training baseline stats — generated during model training and stored here.
# In production, load these from MLflow run artifacts for the active model version.
TRAINING_BASELINE = {
    "error_rate_pct":          {"mean": 0.8,   "std": 1.2,  "p5": 0.0,  "p95": 3.5},
    "p99_latency_ms":          {"mean": 285.0, "std": 98.0, "p5": 120.0,"p95": 520.0},
    "p50_latency_ms":          {"mean": 45.0,  "std": 18.0, "p5": 20.0, "p95": 90.0},
    "latency_skew":            {"mean": 5.8,   "std": 3.2,  "p5": 2.0,  "p95": 14.0},
    "throughput_rps":          {"mean": 42.0,  "std": 15.0, "p5": 12.0, "p95": 78.0},
    "throughput_delta_pct":    {"mean": 2.1,   "std": 12.0, "p5": -18.0,"p95": 22.0},
    "cpu_utilization_pct":     {"mean": 38.0,  "std": 14.0, "p5": 12.0, "p95": 68.0},
    "memory_utilization_pct":  {"mean": 61.0,  "std": 9.0,  "p5": 42.0, "p95": 79.0},
    "gc_pause_ms":             {"mean": 12.0,  "std": 8.0,  "p5": 2.0,  "p95": 32.0},
    "db_connection_pool_wait": {"mean": 8.0,   "std": 12.0, "p5": 0.0,  "p95": 35.0},
    "cache_miss_rate_pct":     {"mean": 18.0,  "std": 8.0,  "p5": 5.0,  "p95": 38.0},
    "downstream_error_rate":   {"mean": 0.3,   "std": 0.6,  "p5": 0.0,  "p95": 1.5},
}

PSI_ALERT_THRESHOLD = 0.2
PSI_RETRAIN_THRESHOLD = 0.25


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index between training distribution and production sample.
    PSI < 0.1: no significant shift
    PSI 0.1-0.2: moderate shift, monitor
    PSI > 0.2: significant shift, alert
    PSI > 0.25: severe shift, trigger retraining
    """
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    if min_val == max_val:
        return 0.0

    bin_edges = np.linspace(min_val, max_val, buckets + 1)
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # Add small constant to avoid log(0)
    expected_pct = (expected_counts + 1e-6) / len(expected)
    actual_pct = (actual_counts + 1e-6) / len(actual)

    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def check_feature_drift(
    recent_predictions: List[Dict],
    feature_names: List[str],
) -> Dict[str, float]:
    """
    Compute PSI for each feature across the last N predictions.
    Returns dict of feature_name → PSI score.

    Requires at least 50 samples for meaningful PSI — returns empty dict otherwise.
    """
    if len(recent_predictions) < 50:
        return {}

    psi_scores = {}

    for i, feature_name in enumerate(feature_names):
        baseline = TRAINING_BASELINE.get(feature_name)
        if baseline is None:
            continue

        # Reconstruct expected distribution from baseline stats
        np.random.seed(42)
        expected = np.random.normal(
            baseline["mean"], baseline["std"], size=1000
        ).clip(baseline["p5"], baseline["p95"])

        actual = np.array([
            p.get("features", {}).get(feature_name, 0.0)
            for p in recent_predictions
        ])

        psi = compute_psi(expected, actual)
        psi_scores[feature_name] = round(psi, 4)

        if psi > PSI_RETRAIN_THRESHOLD:
            logger.warning(
                "feature_drift_severe",
                feature=feature_name,
                psi=psi,
                action="retraining_recommended",
            )
        elif psi > PSI_ALERT_THRESHOLD:
            logger.warning(
                "feature_drift_moderate",
                feature=feature_name,
                psi=psi,
            )

    return psi_scores


def check_prediction_drift(anomaly_rate: float, window_label: str = "1h") -> Optional[str]:
    """
    Check if the current anomaly rate is within expected bounds.
    Returns a warning string if outside bounds, None if healthy.
    """
    if anomaly_rate > 0.15:
        msg = f"High anomaly rate {anomaly_rate:.1%} in {window_label} window — possible incident storm or model false positive surge"
        logger.warning("prediction_drift_high", anomaly_rate=anomaly_rate, window=window_label)
        return msg
    if anomaly_rate < 0.005 and anomaly_rate >= 0:
        msg = f"Very low anomaly rate {anomaly_rate:.1%} in {window_label} window — model may be under-sensitive"
        logger.info("prediction_drift_low", anomaly_rate=anomaly_rate, window=window_label)
        return msg
    return None
