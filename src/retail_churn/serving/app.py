"""Validated FastAPI inference backed exclusively by the MLflow Registry."""
import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from retail_churn.serving.metrics import ApiMetrics
from retail_churn.serving.observability import RequestContextMiddleware, configure_serving_logging
from retail_churn.serving.registry import load_champion
from retail_churn.serving.schemas import PredictionRequest, PredictionResponse

log = logging.getLogger("serving")


def create_app(loader=load_champion, retry_initial=1.0, retry_max=30.0):
    metrics = ApiMetrics()

    async def attempt_load(app, attempt, retry_in):
        try:
            model = await asyncio.to_thread(loader)
        except Exception as error:  # noqa: BLE001 - only the type is logged, never backend details
            metrics.load_failures.labels(type(error).__name__).inc()
            log.error("model_load_failed", extra={"context": {
                "attempt": attempt, "error_type": type(error).__name__, "retry_in_seconds": retry_in}})
            return False
        app.state.predictor = model
        metrics.loaded(model.info)
        log.info("model_loaded", extra={"context": {"attempt": attempt, **model.info}})
        return True

    async def load_until_ready(app):
        attempt, delay = 1, retry_initial
        while not await attempt_load(app, attempt, delay):
            await asyncio.sleep(delay)
            attempt += 1
            delay = min(delay * 2, retry_max)

    @asynccontextmanager
    async def lifespan(app):
        configure_serving_logging()
        app.state.predictor = None
        log.info("service_started")
        # Never load inline: a slow or unreachable Registry must not block liveness.
        # Readiness stays 503 (no prediction traffic) until the model is loaded.
        loading = asyncio.create_task(load_until_ready(app))
        try:
            yield
        finally:
            loading.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await loading
            log.info("service_stopped")

    app = FastAPI(title="Prediction du churn a 90 jours", lifespan=lifespan)
    app.state.predictor = None

    def loaded_version():
        model = app.state.predictor
        return model.info["model_version"] if model is not None else None

    app.add_middleware(RequestContextMiddleware, model_version=loaded_version, metrics=metrics)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        errors = exc.errors()
        for error in errors:
            metrics.validation_errors.labels(error["type"]).inc()
        # Field paths and error types only: values (and messages that may echo them) are never logged.
        log.info("validation_rejected", extra={"context": {"errors": [
            {"field": ".".join(str(part) for part in error["loc"][1:]) or "body", "type": error["type"]}
            for error in errors]}})
        details = [{key: error[key] for key in ("loc", "msg", "type")} for error in errors]
        return JSONResponse(status_code=422, content={"detail": details})

    def predictor():
        model = app.state.predictor
        if model is None:
            raise HTTPException(status_code=503, detail="Modele indisponible dans le Registry")
        return model

    @app.get("/health/live")
    def live():
        # Liveness: the process answers. Never depends on the Registry (no restart loop on outage).
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        return {"status": "ready", "model_version": predictor().info["model_version"]}

    @app.get("/health")
    def health():
        # Kept for compatibility: same contract as readiness.
        return ready()

    @app.get("/model-info")
    def model_info():
        return predictor().info

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        content, media_type = metrics.render()
        return Response(content=content, media_type=media_type)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(body: PredictionRequest):
        model = predictor()
        features = body.features.model_dump()
        try:
            result = PredictionResponse(**model.predict(features),
                                        model_name=model.info["model_name"], model_version=model.info["model_version"])
        except Exception as error:  # noqa: BLE001 - isolate model failures without disclosing details
            log.error("prediction_failed", extra={"context": {"error_type": type(error).__name__}})
            raise HTTPException(status_code=503, detail="Prediction temporairement indisponible") from None
        metrics.prediction(features, result)
        log.info("prediction_completed", extra={"context": {"label": result.label, "model_version": result.model_version}})
        return result

    return app


app = create_app()
