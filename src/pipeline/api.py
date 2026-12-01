"""FastAPI-приложение инференс-сервиса."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from .inference import ModelService
from .schemas import (
    EXAMPLE_FEATURES,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.service = ModelService.load()
    except Exception as exc:  # noqa: BLE001  # сервис жив, но модель не загружена
        app.state.service = None
        app.state.load_error = str(exc)
    else:
        app.state.load_error = None
    yield


app = FastAPI(
    title="Breast Cancer Inference Service",
    version="1.0.0",
    description="HTTP-инференс итоговой модели (WDBC). Контракт описан Pydantic-схемами.",
    lifespan=lifespan,
)

_PREDICT_EXAMPLE = {"features": EXAMPLE_FEATURES}


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Готовность приложения и модели."""
    service = getattr(app.state, "service", None)
    if service is not None and service.is_ready:
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_version=service.model_version,
            run_id=service.run_id,
        )
    return HealthResponse(
        status="error",
        model_loaded=False,
        detail=getattr(app.state, "load_error", "модель не загружена"),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["inference"],
    openapi_extra={"requestBody": {
        "content": {"application/json": {"example": _PREDICT_EXAMPLE}}
    }},
)
def predict(req: PredictRequest) -> PredictResponse:
    """Предсказание по 30 признакам. Один запрос не меняет состояние модели."""
    service = getattr(app.state, "service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Модель недоступна: {getattr(app.state, 'load_error', 'не загружена')}",
        )
    result = service.predict(req.features)
    return PredictResponse(**result)
