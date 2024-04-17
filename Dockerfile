FROM python:3.11-slim AS base
WORKDIR /app

# System deps: libpq for psycopg2, curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM base AS train
# Separate training stage — run `docker build --target train` to train model
COPY . .
RUN python scripts/train.py

FROM base AS production
RUN useradd -r -s /bin/false appuser
COPY --from=train /app/models ./models
COPY . .
RUN chown -R appuser /app
USER appuser

ARG APP_VERSION=local
ENV APP_VERSION=${APP_VERSION} \
    FLASK_ENV=production \
    PYTHONUNBUFFERED=1

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -sf http://localhost:5000/health || exit 1

CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "--timeout", "30", "app:create_app()"]
