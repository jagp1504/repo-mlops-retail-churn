"""Prometheus metrics for the API: technical health and model monitoring.

Labels are bounded (route templates, status codes, class labels, model version, error types).
Customer feature values are only aggregated into fixed histogram buckets, never used as labels.
Each app gets its own registry so tests and reloads never collide.
"""
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
PROBABILITY_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
FEATURE_BUCKETS = {
    "recency_days": (7, 30, 60, 90, 180, 270, 365),
    "tenure_days": (30, 90, 180, 365, 540, 730),
    "frequency_90d": (0, 1, 2, 3, 5, 10, 20, 50),
    "monetary_90d": (0, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
}


class ApiMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        ProcessCollector(registry=self.registry)
        PlatformCollector(registry=self.registry)
        r = self.registry
        self.requests = Counter("http_requests", "Requetes HTTP", ["method", "route", "status"], registry=r)
        self.latency = Histogram("http_request_duration_seconds", "Duree des requetes HTTP", ["route"],
                                 buckets=LATENCY_BUCKETS, registry=r)
        self.in_progress = Gauge("http_requests_in_progress", "Requetes en cours", registry=r)
        self.predictions = Counter("predictions", "Predictions servies", ["label", "model_version"], registry=r)
        self.probability = Histogram("prediction_probability", "Probabilite de churn predite",
                                     buckets=PROBABILITY_BUCKETS, registry=r)
        self.features = {name: Histogram(f"model_input_{name}", f"Distribution de {name} en entree",
                                         buckets=buckets, registry=r)
                         for name, buckets in FEATURE_BUCKETS.items()}
        self.is_uk = Counter("model_input_is_uk", "Clients UK (1) ou hors UK (0) en entree", ["is_uk"], registry=r)
        self.model_info = Gauge("model_info", "Modele servi (valeur 1)",
                                ["model_name", "model_version", "source_model_version"], registry=r)
        self.model_loaded = Gauge("model_loaded", "1 si le modele est charge", registry=r)
        self.load_failures = Counter("model_load_failures", "Echecs de chargement du modele", ["error_type"],
                                     registry=r)
        self.validation_errors = Counter("validation_errors", "Erreurs de validation des entrees", ["type"],
                                         registry=r)

    def request(self, method, route, status, seconds):
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(route).observe(seconds)

    def prediction(self, features, result):
        self.predictions.labels(str(result.label), result.model_version).inc()
        self.probability.observe(result.probability)
        for name, histogram in self.features.items():
            histogram.observe(features[name])
        self.is_uk.labels(str(features["is_uk"])).inc()

    def loaded(self, info):
        self.model_info.labels(info["model_name"], str(info["model_version"]),
                               str(info.get("source_model_version", "unknown"))).set(1)
        self.model_loaded.set(1)

    def render(self):
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
