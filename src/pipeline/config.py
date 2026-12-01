"""Слой конфигурации: переменные окружения + YAML-конфиги train/inference.

Формат: YAML для параметров обучения/инференса, переменные окружения (через
pydantic-settings) для значений, зависящих от среды запуска. Секретов в коде нет.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Корень проекта: src/pipeline/config.py -> parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

PLACEHOLDER_PREFIXES = ("REPLACE_", "TODO", "CHANGE_ME", "<")


def _resolve(path: str | Path) -> Path:
    """Переносимый путь: относительные пути считаются от корня проекта."""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


class EnvSettings(BaseSettings):
    """Настройки окружения из .env (см. .env.example). Обязательных секретов нет."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "dev"
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    mlflow_tracking_uri: str = "./mlruns"
    mlflow_experiment_name: str = "breast_cancer"
    host: str = "0.0.0.0"
    port: int = 8000
    model_version: str = "1.0.0"

    def abs(self, path: str | Path) -> Path:
        return _resolve(path)


class SplitConfig(BaseModel):
    test_size: float = Field(gt=0, lt=1)
    val_size: float = Field(gt=0, lt=1)
    random_state: int
    stratify: bool = True
    balance_train: bool = False

    @model_validator(mode="after")
    def _check_sizes(self) -> "SplitConfig":
        if self.test_size + self.val_size >= 1:
            raise ValueError("test_size + val_size должен быть меньше 1.0")
        return self


class ExperimentSpec(BaseModel):
    name: str
    model: Literal["logreg", "random_forest", "hgb"]
    params: dict = Field(default_factory=dict)


class TrainConfig(BaseModel):
    split: SplitConfig
    preprocess_version: str
    select_k: int = Field(default=20, gt=0)
    experiments: list[ExperimentSpec]
    selection_metric: Literal["roc_auc", "balanced_accuracy"]

    @field_validator("experiments")
    @classmethod
    def _at_least_three(cls, v: list[ExperimentSpec]) -> list[ExperimentSpec]:
        if len(v) < 3:
            raise ValueError("Нужно минимум 3 эксперимента для сравнения")
        return v


class ModelRef(BaseModel):
    run_id: str
    path: Path
    version: str

    @field_validator("run_id")
    @classmethod
    def _no_placeholder(cls, v: str) -> str:
        if not v or any(v.upper().startswith(p) for p in PLACEHOLDER_PREFIXES):
            raise ValueError(
                "model.run_id не заполнен: укажите MLflow run_id итогового "
                "эксперимента (см. README, раздел 'Обучение')."
            )
        return v


class InferenceConfig(BaseModel):
    preprocess_version: str
    positive_label: str = "malignant"
    model: ModelRef

    @model_validator(mode="before")
    @classmethod
    def _require_model(cls, data: dict) -> dict:
        if "model" not in data or data.get("model") is None:
            raise ValueError("В конфиге inference обязательна секция model")
        return data


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Файл конфигурации не найден: {path}")
    with open(path, encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ValueError(f"Некорректный YAML (ожидался mapping): {path}")
    return loaded


def get_env() -> EnvSettings:
    return EnvSettings()


def load_train_config(path: str | Path | None = None) -> TrainConfig:
    p = Path(path) if path else CONFIG_DIR / "train.yaml"
    return TrainConfig.model_validate(_read_yaml(_resolve(p)))


def load_inference_config(path: str | Path | None = None) -> InferenceConfig:
    p = Path(path) if path else CONFIG_DIR / "inference.yaml"
    cfg = InferenceConfig.model_validate(_read_yaml(_resolve(p)))
    # path должен существовать после обучения
    cfg.model.path = _resolve(cfg.model.path)
    return cfg
