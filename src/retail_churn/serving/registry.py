"""Resolve the alias once, then load that immutable Registry version."""
import os

import mlflow.pyfunc
import pandas as pd
from mlflow import MlflowClient


class RegistryPredictor:
    def __init__(self, model, info):
        self.model = model
        self.info = info

    def predict(self, features):
        row = self.model.predict(pd.DataFrame([features], dtype=float)).iloc[0]
        return {"probability": float(row.probability), "label": int(row.label)}


def load_champion():
    uri = os.environ["MLFLOW_TRACKING_URI"]
    name = os.environ.get("MODEL_NAME", "retail-churn-api")
    client = MlflowClient(tracking_uri=uri)
    version = client.get_model_version_by_alias(name, "champion")
    mlflow.set_tracking_uri(uri)
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")
    metadata = model.metadata.metadata or {}
    return RegistryPredictor(model, {"model_name": name, "model_version": str(version.version),
                                    "alias": "champion", "run_id": version.run_id, **metadata})
