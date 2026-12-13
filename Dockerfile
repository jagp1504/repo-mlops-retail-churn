FROM python:3.12-slim-bookworm
WORKDIR /app
COPY requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt && useradd --create-home app
COPY src/retail_churn/ /app/src/retail_churn/
# The service retries Registry loading itself (backoff up to 30 s): one MLflow call must fail fast.
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=0 MLFLOW_HTTP_REQUEST_TIMEOUT=30
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/ready',timeout=3)"
CMD ["uvicorn", "retail_churn.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
