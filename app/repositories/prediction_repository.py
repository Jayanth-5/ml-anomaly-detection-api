"""
Prediction persistence: stores every prediction with its feature values,
model version, and outcome for audit, drift detection, and retraining.

Why store every prediction (not just anomalies):
  - Drift detection needs the full distribution, not just anomaly flags
  - False negative analysis requires comparing normal predictions against
    incidents that were later confirmed (manual join against incident records)
  - Model performance metrics (precision/recall on labeled incidents) are
    computed from this table by the weekly model evaluation job

Table design: append-only. No updates. Corrections are new rows with a
'superseded_by' reference.
"""

import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
import structlog
from sqlalchemy import create_engine, text
from sqlalchemy.pool import QueuePool

logger = structlog.get_logger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:localdev@localhost:5432/ml_anomaly")

engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,  # Reconnect on stale connections
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              BIGSERIAL PRIMARY KEY,
    service_id      VARCHAR(100),
    model_version   VARCHAR(50)  NOT NULL,
    is_anomaly      BOOLEAN      NOT NULL,
    anomaly_score   FLOAT        NOT NULL,
    confidence      FLOAT        NOT NULL,
    features        JSONB        NOT NULL,
    risk_factors    JSONB,
    latency_ms      INTEGER,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_service_anomaly
    ON predictions (service_id, is_anomaly, created_at DESC)
    WHERE is_anomaly = true;

CREATE INDEX IF NOT EXISTS idx_predictions_model_version
    ON predictions (model_version, created_at DESC);

CREATE TABLE IF NOT EXISTS model_metrics (
    id              BIGSERIAL PRIMARY KEY,
    model_version   VARCHAR(50)  NOT NULL,
    metric_name     VARCHAR(100) NOT NULL,
    metric_value    FLOAT        NOT NULL,
    window_start    TIMESTAMPTZ,
    window_end      TIMESTAMPTZ,
    recorded_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_model_metrics_version
    ON model_metrics (model_version, metric_name, recorded_at DESC);
"""


def init_schema():
    try:
        with engine.connect() as conn:
            conn.execute(text(SCHEMA))
            conn.commit()
        logger.info("db_schema_initialized")
    except Exception as e:
        logger.error("db_schema_init_failed", error=str(e))


def record_prediction(
    *,
    service_id: Optional[str],
    model_version: str,
    is_anomaly: bool,
    anomaly_score: float,
    confidence: float,
    features: Dict[str, float],
    risk_factors: Optional[Dict[str, Any]] = None,
    latency_ms: Optional[int] = None,
) -> Optional[int]:
    """
    Persist a prediction record. Returns the row ID on success, None on failure.
    Failures are logged but never raised — prediction storage must not block the API response.
    """
    try:
        with engine.connect() as conn:
            result = conn.execute(
                text("""
                    INSERT INTO predictions
                        (service_id, model_version, is_anomaly, anomaly_score,
                         confidence, features, risk_factors, latency_ms)
                    VALUES
                        (:service_id, :model_version, :is_anomaly, :anomaly_score,
                         :confidence, :features::jsonb, :risk_factors::jsonb, :latency_ms)
                    RETURNING id
                """),
                {
                    "service_id": service_id,
                    "model_version": model_version,
                    "is_anomaly": is_anomaly,
                    "anomaly_score": float(anomaly_score),
                    "confidence": float(confidence),
                    "features": str(features).replace("'", '"'),
                    "risk_factors": str(risk_factors).replace("'", '"') if risk_factors else "null",
                    "latency_ms": latency_ms,
                },
            )
            conn.commit()
            return result.scalar()
    except Exception as e:
        logger.error("prediction_record_failed", error=str(e))
        return None


def get_recent_predictions(limit: int = 500, service_id: Optional[str] = None) -> List[Dict]:
    """Fetch recent predictions for drift analysis."""
    try:
        with engine.connect() as conn:
            query = """
                SELECT is_anomaly, anomaly_score, features, model_version, created_at
                FROM predictions
                WHERE (:service_id IS NULL OR service_id = :service_id)
                ORDER BY created_at DESC
                LIMIT :limit
            """
            result = conn.execute(text(query), {"service_id": service_id, "limit": limit})
            return [dict(row._mapping) for row in result]
    except Exception as e:
        logger.error("get_recent_predictions_failed", error=str(e))
        return []


def get_anomaly_rate(window_minutes: int = 60, service_id: Optional[str] = None) -> Optional[float]:
    try:
        with engine.connect() as conn:
            result = conn.execute(
                text("""
                    SELECT
                        COUNT(*) FILTER (WHERE is_anomaly) AS anomalies,
                        COUNT(*) AS total
                    FROM predictions
                    WHERE created_at >= NOW() - INTERVAL ':window minutes'
                      AND (:service_id IS NULL OR service_id = :service_id)
                """.replace(":window", str(window_minutes))),
                {"service_id": service_id},
            )
            row = result.fetchone()
            if row and row.total > 0:
                return row.anomalies / row.total
            return None
    except Exception as e:
        logger.error("get_anomaly_rate_failed", error=str(e))
        return None
