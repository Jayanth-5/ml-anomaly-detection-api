import os
import structlog
from flask import Flask
from dotenv import load_dotenv
from prometheus_flask_exporter import PrometheusMetrics

load_dotenv()

logger = structlog.get_logger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)

    # Prometheus metrics: /metrics endpoint is scraped by the monitoring stack.
    # We track prediction latency, anomaly rate, and model version as custom metrics.
    metrics = PrometheusMetrics(app, default_labels={"service": "ml-anomaly-api"})
    metrics.info("app_info", "ML Anomaly API", version=os.getenv("APP_VERSION", "local"))

    # Register blueprints
    from app.routes.predict import predict_bp
    from app.routes.health import health_bp
    from app.routes.model import model_bp

    app.register_blueprint(predict_bp, url_prefix="/api")
    app.register_blueprint(model_bp, url_prefix="/api")
    app.register_blueprint(health_bp)

    # Initialize DB schema and load model on startup
    with app.app_context():
        try:
            from app.repositories.prediction_repository import init_schema
            init_schema()
        except Exception as e:
            logger.warning("db_init_skipped", error=str(e))

        from app.services.model_registry import get_model_registry
        registry = get_model_registry()
        loaded = registry.load_production_model()
        if loaded:
            logger.info("startup_model_loaded", version=registry.get_version())
        else:
            logger.error("startup_model_load_failed")

    return app
