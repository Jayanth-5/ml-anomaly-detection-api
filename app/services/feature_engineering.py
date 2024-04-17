"""
Feature engineering for cloud infrastructure anomaly detection.

Domain: APM (Application Performance Monitoring) — detecting anomalous behavior
in service-level metrics from a microservices platform.

Why Isolation Forest for this domain:
  - APM anomalies are high-dimensional (many correlated metrics per service)
  - Labeled anomaly data is rare — operators don't retroactively label every
    incident precisely, so supervised models are impractical without extensive
    manual labeling work
  - Isolation Forest is efficient at high dimensionality (doesn't require
    distance calculations) and handles the "needle in a haystack" distribution
    common in infrastructure metrics (>95% normal, <5% anomalous)
  - Tradeoff: no class probabilities — the decision_function score is
    a proxy for confidence, not a calibrated probability

Feature design decisions:
  - We use ratios and derived features rather than raw counts because absolute
    values vary dramatically across services with different traffic volumes
  - All features are computed over a 5-minute rolling window, matching the
    alerting granularity used by the ops team
  - Feature names are human-readable because the risk_factors output is
    shown directly to on-call engineers in the incident dashboard
"""

import numpy as np
import pandas as pd
from typing import Dict, Any


FEATURE_NAMES = [
    "error_rate_pct",           # HTTP 5xx / total requests * 100
    "p99_latency_ms",           # 99th percentile response time
    "p50_latency_ms",           # Median response time
    "latency_skew",             # p99 / p50 — spikes here indicate tail latency issue
    "throughput_rps",           # Requests per second (5m window)
    "throughput_delta_pct",     # % change vs previous 5m window
    "cpu_utilization_pct",      # Container CPU %
    "memory_utilization_pct",   # Container memory %
    "gc_pause_ms",              # JVM/Node GC pause time (where available)
    "db_connection_pool_wait",  # Time waiting for DB connection (ms)
    "cache_miss_rate_pct",      # Redis/Memcache miss rate
    "downstream_error_rate",    # Dependency 5xx rate (weighted avg)
]


def compute_features(raw_metrics: Dict[str, Any]) -> np.ndarray:
    """
    Transform raw APM telemetry into the feature vector expected by the model.

    raw_metrics keys match what the telemetry collector exports. Missing keys
    default to 0 rather than raising — partial telemetry is common during
    deployments and network partitions. The model was trained with zero-imputed
    missing values, so this is consistent.

    Args:
        raw_metrics: dict of metric name → value from telemetry pipeline

    Returns:
        numpy array of shape (1, 12) — one feature vector
    """
    def safe_get(key: str, default: float = 0.0) -> float:
        val = raw_metrics.get(key, default)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        return float(val)

    total_requests = safe_get("total_requests_5m", 1)  # avoid div/0

    error_rate = safe_get("error_count_5m") / max(total_requests, 1) * 100
    p99 = safe_get("latency_p99_ms")
    p50 = safe_get("latency_p50_ms", 1)
    latency_skew = p99 / max(p50, 1)
    throughput = total_requests / 300  # 5m window → rps
    throughput_prev = safe_get("total_requests_prev_5m", total_requests)
    throughput_delta = (total_requests - throughput_prev) / max(throughput_prev, 1) * 100

    features = [
        error_rate,
        p99,
        p50,
        latency_skew,
        throughput,
        throughput_delta,
        safe_get("cpu_pct"),
        safe_get("memory_pct"),
        safe_get("gc_pause_ms"),
        safe_get("db_pool_wait_ms"),
        safe_get("cache_miss_pct"),
        safe_get("downstream_error_pct"),
    ]

    return np.array(features, dtype=np.float64).reshape(1, -1)


def features_to_dict(feature_vector: np.ndarray) -> Dict[str, float]:
    """Map feature array back to named dict for risk_factors output."""
    flat = feature_vector.flatten()
    return {
        name: round(float(flat[i]), 4)
        for i, name in enumerate(FEATURE_NAMES)
        if i < len(flat)
    }


def validate_feature_vector(vector: np.ndarray) -> bool:
    """
    Basic sanity check on feature values before sending to the model.
    Prevents obviously corrupt telemetry from generating misleading predictions.
    """
    if vector.shape[1] != len(FEATURE_NAMES):
        return False
    if np.any(np.isnan(vector)) or np.any(np.isinf(vector)):
        return False
    # Error rate and utilization percentages should be 0-100
    if vector[0, 0] < 0 or vector[0, 0] > 100:
        return False
    return True
