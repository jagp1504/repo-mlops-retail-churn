"""Initialize the private artifact bucket and start one MLflow worker."""
import os
import time
from urllib.parse import quote

import boto3
from botocore.exceptions import BotoCoreError, ClientError

client = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])
for attempt in range(60):
    try:
        client.head_bucket(Bucket="mlflow")
        break
    except ClientError:
        try:
            client.create_bucket(Bucket="mlflow")
            break
        except (BotoCoreError, ClientError):
            time.sleep(1)
    except BotoCoreError:
        time.sleep(1)
else:
    raise RuntimeError("Artifact bucket unavailable after retries")
password = quote(os.environ["POSTGRES_PASSWORD"], safe="")
uri = f"postgresql+psycopg2://mlflow:{password}@postgres:5432/mlflow"
os.execvp("mlflow", ["mlflow", "server", "--backend-store-uri", uri,
                     "--serve-artifacts", "--artifacts-destination", "s3://mlflow/artifacts",
                     "--host", "0.0.0.0", "--port", "5000", "--workers", "1",
                     "--gunicorn-opts", "--threads 4 --timeout 120"])
