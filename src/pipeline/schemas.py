"""Pydantic-схемы HTTP-контракта сервиса."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .features import FEATURE_NAMES, TARGET_NAME  # noqa: F401  (TARGET_NAME для описания)

N_FEATURES = len(FEATURE_NAMES)  # 30

# Реальный пример злокачественного случая (строка WDBC id=842302).
EXAMPLE_FEATURES = [
    17.99,
    10.38,
    122.8,
    1001.0,
    0.1184,
    0.2776,
    0.3001,
    0.1471,
    0.2419,
    0.07871,
    1.095,
    0.9053,
    8.589,
    153.4,
    0.006399,
    0.04904,
    0.05373,
    0.01587,
    0.03003,
    0.006193,
    25.38,
    17.33,
    184.6,
    2019.0,
    0.1622,
    0.6656,
    0.7119,
    0.2654,
    0.4601,
    0.1189,
]


class PredictRequest(BaseModel):
    """Вход сервиса: 30 сырых числовых признаков WDBC в каноническом порядке."""

    features: list[float] = Field(
        ...,
        description=f"{N_FEATURES} значений в порядке: " + ", ".join(FEATURE_NAMES),
        json_schema_extra={"example": EXAMPLE_FEATURES},
    )

    @field_validator("features")
    @classmethod
    def _check_length(cls, v: list[float]) -> list[float]:
        if len(v) != N_FEATURES:
            raise ValueError(f"Нужно ровно {N_FEATURES} числовых признаков, получено {len(v)}")
        return v


class PredictResponse(BaseModel):
    label: Literal["malignant", "benign"] = Field(description="Прогноз класса")
    label_code: int = Field(description="1 = malignant (рак), 0 = benign")
    probability_malignant: float = Field(ge=0, le=1, description="Вероятность злокачественности")
    model_version: str = Field(description="Версия итоговой модели")
    run_id: str = Field(description="MLflow run_id модели (идентификатор артефакта)")
    positive_label: str = Field(description="Какой класс считается положительным")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "error"]
    model_loaded: bool
    model_version: str | None = None
    run_id: str | None = None
    detail: str | None = None
