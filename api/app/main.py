"""FastAPI app: POST /predict (x-api-key), GET /health. Swagger at /docs."""
import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from api.app.config import settings
from api.app.model_service import ModelService
from api.app.schemas import PredictionRequest, PredictionResponse
from api.app.security import require_api_key

logger = logging.getLogger("fraud-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_service = ModelService.load()
    if settings.using_default_key:
        logger.warning("API_KEY is the default value — set it in .env before deploying.")
    logger.info(
        "Loaded model %s version=%s threshold=%.6f",
        settings.MODEL_NAME,
        app.state.model_service.model_version,
        app.state.model_service.threshold,
    )
    yield


app = FastAPI(
    title="Bank Fraud Prediction API",
    description=(
        "XGBoost fraud classifier (29 input features, all mandatory). "
        "Authenticate with the `x-api-key` header. "
        "Optionally pass `threshold` in the body to adjust the decision boundary."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health")
def health(request: Request):
    svc: ModelService = request.app.state.model_service
    return {"status": "ok", "model_name": settings.MODEL_NAME, "model_version": svc.model_version}


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
def predict(payload: PredictionRequest, request: Request):
    svc: ModelService = request.app.state.model_service
    t0 = time.perf_counter()
    features = payload.model_dump(exclude={"threshold"})
    score, is_fraud, threshold = svc.predict(features, payload.threshold)
    return PredictionResponse(
        model_name=settings.MODEL_NAME,
        model_version=svc.model_version,
        fraud_score=score,
        is_fraud=is_fraud,
        threshold=threshold,
        request_id=uuid4().hex,
        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
    )
