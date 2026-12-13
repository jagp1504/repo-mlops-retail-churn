"""Validated FastAPI inference backed exclusively by the MLflow Registry."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from retail_churn.logging_setup import configure_logging
from retail_churn.serving.registry import load_champion
from retail_churn.serving.schemas import PredictionRequest, PredictionResponse

log = logging.getLogger("serving")


def create_app(loader=load_champion):
    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        app.state.predictor = None
        try:
            app.state.predictor = loader()
            log.info("model_loaded", extra={"context": app.state.predictor.info})
        except Exception:  # noqa: BLE001 - isolate Registry/model failures without disclosing details
            log.error("model_load_failed")
        yield
        log.info("service_stopped")

    app = FastAPI(title="Prediction du churn a 90 jours", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    def predictor():
        model = app.state.predictor
        if model is None:
            raise HTTPException(status_code=503, detail="Modele indisponible dans le Registry")
        return model

    @app.get("/health")
    def health():
        model = predictor()
        return {"status": "ok", "model_version": model.info["model_version"]}

    @app.get("/model-info")
    def model_info():
        return predictor().info

    @app.post("/predict", response_model=PredictionResponse)
    def predict(body: PredictionRequest):
        model = predictor()
        try:
            result = PredictionResponse(**model.predict(body.features.model_dump()),
                                        model_name=model.info["model_name"], model_version=model.info["model_version"])
        except Exception:  # noqa: BLE001 - isolate Registry/model failures without disclosing details
            log.error("prediction_failed")
            raise HTTPException(status_code=503, detail="Prediction temporairement indisponible") from None
        log.info("prediction_completed", extra={"context": {"label": result.label, "model_version": result.model_version}})
        return result

    return app


app = create_app()
