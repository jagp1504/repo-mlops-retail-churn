"""Spark 4 RF inference using normalized leaf distributions, without a JVM."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


class Forest:
    def __init__(self, document):
        self.features = document["features"]
        self.trees = document["trees"]
        if not self.features or not self.trees:
            raise ValueError("Empty forest")

    def predict(self, frame):
        if set(frame.columns) != set(self.features):
            raise ValueError("Feature names differ from the model contract")
        values = frame[self.features].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Features must be finite")
        probabilities = []
        for row in values:
            votes = []
            for tree in self.trees:
                node = tree["0"]
                for _ in range(len(tree)):
                    if "probability" in node:
                        votes.append(node["probability"])
                        break
                    child = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
                    node = tree[str(child)]
                else:
                    raise ValueError("Invalid cyclic tree")
            probabilities.append(sum(votes) / len(votes))
        return pd.DataFrame({"probability": probabilities,
                             "label": [int(value > 0.5) for value in probabilities]})


def _load_pyfunc(data_path):
    return Forest(json.loads(Path(data_path).read_text()))
