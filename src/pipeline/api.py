"""FastAPI-приложение инференс-сервиса.

create_app() — фабрика для продакшена и тестов (позволяет подменить конфиг/модель).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status

from .inference import ModelService
from .schemas import EXAMPLE_FEATURES, HealthResponse, PredictRequest, PredictResponse

_PREDICT_EXAMPLE = {"features": EXAMPLE_FEATURES}


def create_app(config_path: str | Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.service = ModelService.load(app.state.config_path)
        except Exception as exc:  # noqa: BLE001  # сервис жив, модель не загружена
            app.state.service = None
            app.state.load_error = str(exc)
        else:
            app.state.load_error = None
        yield

    app = FastAPI(
        title="Breast Cancer Inference Service",
        version="1.0.0",
        description=(
            "HTTP-инференс итоговой модели (WDBC). "
            "GET /health — готовность, POST /predict — предсказание."
        ),
        lifespan=lifespan,
    )
    app.state.config_path = config_path

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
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
        openapi_extra={
            "requestBody": {"content": {"application/json": {"example": _PREDICT_EXAMPLE}}}
        },
    )
    def predict(req: PredictRequest) -> PredictResponse:
        service = getattr(app.state, "service", None)
        if service is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Модель недоступна: {getattr(app.state, 'load_error', 'не загружена')}",
            )
        return PredictResponse(**service.predict(req.features))

    return app


app = create_app()
