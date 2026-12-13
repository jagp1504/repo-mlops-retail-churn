FROM python:3.12-slim-bookworm
WORKDIR /app
COPY requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt && useradd --create-home app
COPY src/retail_churn/ /app/src/retail_churn/
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=4s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health',timeout=3)"
CMD ["uvicorn", "retail_churn.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
