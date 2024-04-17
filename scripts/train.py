"""
Training pipeline for the APM anomaly detection model.

Domain: Cloud infrastructure APM — detecting anomalous service behavior
from 12 telemetry features computed over 5-minute windows.

Dataset: We use the SKAB (Skoltech Anomaly Benchmark) dataset as a
realistic proxy for industrial sensor/infrastructure telemetry. It contains
labeled anomaly windows from real equipment sensors — structurally similar
to APM metrics (continuous, multivariate, rare anomalies).

In production, this script is replaced with the actual telemetry export
from our APM platform (Datadog/New Relic/OpenTelemetry), preprocessed
by the feature engineering pipeline in feature_engineering.py.

Why Isolation Forest:
  - APM anomalies represent ~2-5% of observations — heavy class imbalance
    makes supervised methods require extensive labeled data we don't have
  - High-dimensional metric space (12 features with known correlations)
    where distance-based methods (LOF, DBSCAN) struggle
  - Inference latency target of <10ms rules out ensemble-of-SVMs approaches
  - Isolation Forest isolates anomalies in O(n log n) training time and
    O(log n) inference time — suitable for our throughput
  
  Limitation: Isolation Forest does not produce calibrated probabilities.
  The decision_function score is used as a proxy for confidence but should
  not be interpreted as P(anomaly). A calibrated wrapper (Platt scaling)
  would improve this at the cost of requiring labeled data.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import structlog

logger = structlog.get_logger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = "apm-anomaly-detection"
MODEL_NAME = "apm-anomaly-detector"

# Contamination: expected anomaly fraction in training data.
# Set conservatively at 0.03 (3%) — better to under-flag during training
# and tune at inference time via decision threshold than to bake in a
# high contamination that increases false positives in production.
CONTAMINATION = 0.03
N_ESTIMATORS = 200       # More trees = better isolation but slower training
MAX_SAMPLES = "auto"     # 256 samples per tree — iForest default, good for most datasets
RANDOM_STATE = 42


def load_training_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Load training data from the preprocessed telemetry export.

    Expected file: data/apm_telemetry_training.csv
    Columns: 12 feature columns + optional 'label' column (1=anomaly, 0=normal)

    Falls back to a small synthetic dataset for smoke-testing the pipeline.
    The synthetic data is NOT used for production models — it exists only
    to let engineers run the training script without data access.
    """
    data_path = os.getenv("TRAINING_DATA_PATH", "data/apm_telemetry_training.csv")

    if os.path.exists(data_path):
        logger.info("loading_training_data", path=data_path)
        df = pd.read_csv(data_path)
        feature_cols = [
            "error_rate_pct", "p99_latency_ms", "p50_latency_ms", "latency_skew",
            "throughput_rps", "throughput_delta_pct", "cpu_utilization_pct",
            "memory_utilization_pct", "gc_pause_ms", "db_connection_pool_wait",
            "cache_miss_rate_pct", "downstream_error_rate",
        ]
        X = df[feature_cols].values
        y = df["label"].values if "label" in df.columns else np.zeros(len(df))
        logger.info("training_data_loaded", samples=len(X), labeled=("label" in df.columns))
        return X, y

    logger.warning("training_data_not_found", path=data_path,
                   note="Using synthetic fallback — do not use for production model")

    # Synthetic fallback: realistic APM distributions based on observed baselines
    np.random.seed(RANDOM_STATE)
    n_normal = 9700
    n_anomaly = 300

    normal = np.column_stack([
        np.random.lognormal(0, 0.5, n_normal),           # error_rate_pct
        np.random.lognormal(5.5, 0.3, n_normal),          # p99_latency_ms
        np.random.lognormal(3.8, 0.3, n_normal),          # p50_latency_ms
        np.random.lognormal(1.6, 0.4, n_normal),          # latency_skew
        np.random.normal(42, 15, n_normal).clip(1),       # throughput_rps
        np.random.normal(2, 12, n_normal),                # throughput_delta_pct
        np.random.normal(38, 14, n_normal).clip(0, 100),  # cpu_utilization_pct
        np.random.normal(61, 9, n_normal).clip(0, 100),   # memory_utilization_pct
        np.random.lognormal(2.2, 0.5, n_normal),          # gc_pause_ms
        np.random.lognormal(1.8, 0.8, n_normal),          # db_pool_wait_ms
        np.random.normal(18, 8, n_normal).clip(0, 100),   # cache_miss_rate_pct
        np.random.lognormal(-1.5, 0.8, n_normal),         # downstream_error_rate
    ])

    # Anomaly patterns: high error rates, latency spikes, resource saturation
    anomaly = np.column_stack([
        np.random.uniform(15, 80, n_anomaly),             # high error rates
        np.random.uniform(2000, 15000, n_anomaly),        # latency spikes
        np.random.uniform(500, 3000, n_anomaly),
        np.random.uniform(8, 30, n_anomaly),              # extreme skew
        np.random.uniform(0, 5, n_anomaly),               # throughput collapse
        np.random.uniform(-90, -50, n_anomaly),           # sharp drop
        np.random.uniform(85, 100, n_anomaly),            # CPU saturation
        np.random.uniform(88, 100, n_anomaly),            # memory pressure
        np.random.uniform(200, 2000, n_anomaly),          # GC storms
        np.random.uniform(500, 5000, n_anomaly),          # DB pool exhaustion
        np.random.uniform(60, 100, n_anomaly),
        np.random.uniform(20, 80, n_anomaly),
    ])

    X = np.vstack([normal, anomaly])
    y = np.array([0] * n_normal + [1] * n_anomaly)
    return X, y


def evaluate_model(pipeline, X_test, y_test) -> dict:
    """
    Evaluate on labeled test set if labels are available.
    Isolation Forest predictions: -1 = anomaly, 1 = normal.
    We convert to binary (1 = anomaly, 0 = normal) for standard metrics.
    """
    has_labels = np.any(y_test == 1)
    predictions = pipeline.predict(X_test)
    binary_preds = (predictions == -1).astype(int)
    scores = pipeline.decision_function(X_test)

    metrics = {
        "anomaly_rate": round(binary_preds.mean(), 4),
        "n_test_samples": len(X_test),
    }

    if has_labels:
        metrics.update({
            "precision": round(precision_score(y_test, binary_preds, zero_division=0), 4),
            "recall": round(recall_score(y_test, binary_preds, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, binary_preds, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_test, -scores), 4),  # flip scores: lower = more anomalous
        })
        logger.info("evaluation_complete", **metrics)
    else:
        logger.info("evaluation_unsupervised", anomaly_rate=metrics["anomaly_rate"])

    return metrics


def train():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y = load_training_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=(y if np.any(y == 1) else None)
    )

    with mlflow.start_run() as run:
        params = {
            "n_estimators": N_ESTIMATORS,
            "contamination": CONTAMINATION,
            "max_samples": MAX_SAMPLES,
            "random_state": RANDOM_STATE,
            "n_train_samples": len(X_train),
        }
        mlflow.log_params(params)

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", IsolationForest(
                n_estimators=N_ESTIMATORS,
                contamination=CONTAMINATION,
                max_samples=MAX_SAMPLES,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ))
        ])

        logger.info("training_started", run_id=run.info.run_id, **params)
        pipeline.fit(X_train)

        metrics = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Log feature baseline stats as artifact for drift detection reference
        baseline = {
            "feature_names": [
                "error_rate_pct", "p99_latency_ms", "p50_latency_ms", "latency_skew",
                "throughput_rps", "throughput_delta_pct", "cpu_utilization_pct",
                "memory_utilization_pct", "gc_pause_ms", "db_connection_pool_wait",
                "cache_miss_rate_pct", "downstream_error_rate",
            ],
            "training_stats": {
                name: {
                    "mean": round(float(X_train[:, i].mean()), 4),
                    "std": round(float(X_train[:, i].std()), 4),
                    "p5": round(float(np.percentile(X_train[:, i], 5)), 4),
                    "p95": round(float(np.percentile(X_train[:, i], 95)), 4),
                }
                for i, name in enumerate([
                    "error_rate_pct", "p99_latency_ms", "p50_latency_ms", "latency_skew",
                    "throughput_rps", "throughput_delta_pct", "cpu_utilization_pct",
                    "memory_utilization_pct", "gc_pause_ms", "db_connection_pool_wait",
                    "cache_miss_rate_pct", "downstream_error_rate",
                ])
            }
        }
        with open("/tmp/feature_baseline.json", "w") as f:
            json.dump(baseline, f, indent=2)
        mlflow.log_artifact("/tmp/feature_baseline.json")

        # Save local pkl and log to MLflow
        os.makedirs("models", exist_ok=True)
        joblib.dump(pipeline, "models/anomaly_model.pkl")
        mlflow.sklearn.log_model(pipeline, "model", registered_model_name=MODEL_NAME)

        logger.info("training_complete", run_id=run.info.run_id, metrics=metrics)
        print(f"\nTraining complete. Run ID: {run.info.run_id}")
        print(f"Metrics: {json.dumps(metrics, indent=2)}")
        print(f"\nTo promote to production in MLflow:")
        print(f"  mlflow models transition-model-version-stage \\")
        print(f"    --model-name {MODEL_NAME} --version <N> --stage Production")


if __name__ == "__main__":
    train()
