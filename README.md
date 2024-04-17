# APM Anomaly Detection API

Real-time and batch anomaly detection for cloud infrastructure metrics. Deployed as a sidecar to the APM telemetry pipeline, scoring 5-minute service snapshots from a microservices platform.

## Problem statement

Alerting on raw thresholds (CPU > 80%, latency > 500ms) produces high false-positive rates in environments with variable traffic. An engineer on-call receives ~50 threshold alerts per shift, of which ~10 represent actual incidents. This service uses Isolation Forest on 12 correlated APM features to reduce alert volume by filtering out threshold breaches that match known-normal behavior patterns.

## Architecture

```
APM Telemetry (Datadog/OTel)
         │ raw metrics (5m windows)
         ▼
  Feature Engineering          ← compute_features()
         │ 12-dimensional vector
         ▼
  Isolation Forest Pipeline    ← StandardScaler + IsolationForest
         │ anomaly score + label
         ▼
  Prediction Persistence       ← PostgreSQL (every prediction stored)
         │
  Drift Monitor                ← PSI per feature, prediction rate tracking
         │
  MLflow Registry              ← model versioning, rollback, experiment tracking
```

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `POST /api/predict` | POST | Single service telemetry → anomaly classification |
| `POST /api/predict/batch` | POST | Batch (up to 500 records) |
| `GET /api/model/version` | GET | Active model version + metadata |
| `POST /api/model/reload` | POST | Live reload from MLflow (no restart) |
| `POST /api/model/rollback` | POST | Demote current → promote Staging |
| `GET /api/model/metrics` | GET | Drift scores, anomaly rates, PSI per feature |
| `POST /api/model/retrain` | POST | Signal retraining pipeline |
| `GET /health` | GET | Service + model health |
| `GET /metrics` | GET | Prometheus scrape endpoint |

## Prediction Request

```json
POST /api/predict
{
  "service_id": "payment-service",
  "metrics": {
    "total_requests_5m": 12600,
    "error_count_5m": 63,
    "latency_p99_ms": 320.0,
    "latency_p50_ms": 48.0,
    "total_requests_prev_5m": 12400,
    "cpu_pct": 42.0,
    "memory_pct": 65.0,
    "gc_pause_ms": 14.0,
    "db_pool_wait_ms": 9.0,
    "cache_miss_pct": 18.0,
    "downstream_error_pct": 0.4
  }
}
```

Response:
```json
{
  "is_anomaly": false,
  "anomaly_score": -0.082,
  "confidence": 0.082,
  "label": "NORMAL",
  "model_version": "3",
  "latency_ms": 8,
  "features": { "error_rate_pct": 0.5, "p99_latency_ms": 320.0, ... },
  "risk_factors": null
}
```

## Model Details

**Algorithm:** Isolation Forest with StandardScaler preprocessing

**Why Isolation Forest:**
- APM anomalies are ~2-5% of observations (heavy imbalance)
- No labeled training data available for supervised approach
- Inference target <10ms — rules out distance-based methods
- Handles correlated high-dimensional features better than univariate thresholds

**Limitations:**
- Decision function score is not a calibrated probability
- Cannot explain *why* a point is anomalous (only which features deviate)
- Contamination parameter requires periodic review as baseline shifts

## Local Development

```bash
# Full stack: API + PostgreSQL + Redis + MLflow + Prometheus + Grafana
docker-compose up --build

# Train model
docker-compose run api python scripts/train.py

# Run tests
pip install -r requirements.txt
pytest tests/ -v --cov=app

# Promote model to production (after training)
# Open MLflow at http://localhost:5001 → Models → apm-anomaly-detector
# Or via CLI:
mlflow models transition-model-version-stage \
  --model-name apm-anomaly-detector \
  --version 1 \
  --stage Production
```

## Drift Monitoring

PSI thresholds per feature:
- `< 0.1` — stable, no action
- `0.1–0.2` — moderate shift, monitor
- `> 0.2` — significant shift, Slack alert
- `> 0.25` — severe shift, retraining recommended

Prediction rate thresholds:
- `> 15%` anomaly rate — possible incident storm or false positive surge
- `< 0.5%` — model may be under-sensitive

Check current drift: `GET /api/model/metrics?window_minutes=60`
