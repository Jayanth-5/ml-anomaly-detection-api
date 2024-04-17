import pytest
import json
import numpy as np
from unittest.mock import MagicMock, patch
from app import create_app
from app.services.feature_engineering import compute_features, features_to_dict, validate_feature_vector
from app.services.drift_detection import compute_psi, check_prediction_drift


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


VALID_METRICS = {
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
    "downstream_error_pct": 0.4,
}

ANOMALY_METRICS = {
    "total_requests_5m": 600,
    "error_count_5m": 180,       # 30% error rate
    "latency_p99_ms": 8500.0,    # severe spike
    "latency_p50_ms": 1200.0,
    "total_requests_prev_5m": 12400,
    "cpu_pct": 96.0,             # near saturation
    "memory_pct": 94.0,
    "gc_pause_ms": 850.0,        # GC storm
    "db_pool_wait_ms": 2200.0,
    "cache_miss_pct": 88.0,
    "downstream_error_pct": 35.0,
}


# -----------------------------------------------------------------------
# Feature engineering tests
# -----------------------------------------------------------------------
class TestFeatureEngineering:
    def test_compute_features_shape(self):
        vec = compute_features(VALID_METRICS)
        assert vec.shape == (1, 12)

    def test_compute_features_error_rate(self):
        vec = compute_features(VALID_METRICS)
        # 63 errors / 12600 requests * 100 = 0.5%
        assert abs(vec[0, 0] - 0.5) < 0.01

    def test_compute_features_latency_skew(self):
        vec = compute_features(VALID_METRICS)
        # p99 / p50 = 320 / 48 ≈ 6.67
        assert abs(vec[0, 3] - (320.0 / 48.0)) < 0.1

    def test_compute_features_missing_keys_default_zero(self):
        vec = compute_features({"total_requests_5m": 100})
        assert not np.any(np.isnan(vec))
        assert vec.shape == (1, 12)

    def test_validate_feature_vector_valid(self):
        vec = compute_features(VALID_METRICS)
        assert validate_feature_vector(vec) is True

    def test_validate_feature_vector_invalid_error_rate(self):
        vec = compute_features(VALID_METRICS).copy()
        vec[0, 0] = 150.0  # >100%
        assert validate_feature_vector(vec) is False

    def test_features_to_dict_keys(self):
        vec = compute_features(VALID_METRICS)
        d = features_to_dict(vec)
        assert "error_rate_pct" in d
        assert "p99_latency_ms" in d
        assert len(d) == 12


# -----------------------------------------------------------------------
# Drift detection tests
# -----------------------------------------------------------------------
class TestDriftDetection:
    def test_psi_identical_distributions_near_zero(self):
        np.random.seed(42)
        data = np.random.normal(0, 1, 1000)
        psi = compute_psi(data, data.copy())
        assert psi < 0.05

    def test_psi_different_distributions_high(self):
        np.random.seed(42)
        expected = np.random.normal(0, 1, 1000)
        actual = np.random.normal(5, 2, 500)  # clearly different
        psi = compute_psi(expected, actual)
        assert psi > 0.2

    def test_prediction_drift_high_anomaly_rate(self):
        result = check_prediction_drift(0.25, "1h")
        assert result is not None
        assert "High" in result

    def test_prediction_drift_normal_range(self):
        result = check_prediction_drift(0.04, "1h")
        assert result is None


# -----------------------------------------------------------------------
# API endpoint tests
# -----------------------------------------------------------------------
class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        res = client.get("/health")
        assert res.status_code in (200, 200)
        data = json.loads(res.data)
        assert "status" in data
        assert "model_version" in data


class TestPredictEndpoint:
    def test_missing_metrics_returns_400(self, client):
        res = client.post("/api/predict", json={})
        assert res.status_code == 400

    def test_empty_metrics_returns_400(self, client):
        res = client.post("/api/predict", json={"metrics": {}})
        assert res.status_code == 400

    def test_valid_normal_prediction(self, client):
        res = client.post("/api/predict", json={"metrics": VALID_METRICS, "service_id": "auth-service"})
        # Model may not be loaded in CI — accept 200 or 503
        assert res.status_code in (200, 503)
        if res.status_code == 200:
            data = json.loads(res.data)
            assert "is_anomaly" in data
            assert "anomaly_score" in data
            assert "confidence" in data
            assert "label" in data
            assert data["label"] in ("ANOMALY", "NORMAL")
            assert "features" in data

    def test_prediction_response_structure(self, client):
        res = client.post("/api/predict", json={"metrics": VALID_METRICS})
        if res.status_code == 200:
            data = json.loads(res.data)
            assert isinstance(data["is_anomaly"], bool)
            assert isinstance(data["anomaly_score"], float)
            assert 0.0 <= data["confidence"] <= 1.0

    def test_batch_size_limit(self, client):
        records = [{"metrics": VALID_METRICS}] * 501
        res = client.post("/api/predict/batch", json={"records": records})
        assert res.status_code == 400

    def test_batch_empty_records_returns_400(self, client):
        res = client.post("/api/predict/batch", json={"records": []})
        assert res.status_code == 400

    def test_batch_valid_request(self, client):
        records = [
            {"metrics": VALID_METRICS, "service_id": "auth-service"},
            {"metrics": ANOMALY_METRICS, "service_id": "payment-service"},
        ]
        res = client.post("/api/predict/batch", json={"records": records})
        assert res.status_code in (200, 503)
        if res.status_code == 200:
            data = json.loads(res.data)
            assert data["processed"] == 2
            assert "anomaly_rate" in data
