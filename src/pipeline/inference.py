"""Загрузка итоговой модели и предсказание.

Сервис вызывает ровно тот же sklearn-Pipeline, что обучался (Scaler ->
SelectKBest -> классификатор), поэтому препроцессинг train и inference совпадает.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import InferenceConfig, load_inference_config
from .features import FEATURE_NAMES
from .model import load_pipeline


class ModelService:
    def __init__(self, config: InferenceConfig, pipeline, metadata: dict):
        self.config = config
        self.pipeline = pipeline
        self.metadata = metadata
        self.model_version = config.model.version
        self.run_id = config.model.run_id
        self.positive_label = config.positive_label

    @classmethod
    def load(cls, config_path: str | Path | None = None) -> "ModelService":
        cfg = load_inference_config(config_path)
        model_path = Path(cfg.model.path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Артефакт модели не найден: {model_path}. "
                "Запустите 'python scripts/train.py' для его воспроизведения."
            )
        pipe = load_pipeline(model_path)
        meta_path = model_path.parent / "metadata.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(cfg, pipe, metadata)

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def predict(self, features: list[float]) -> dict:
        frame = pd.DataFrame([features], columns=FEATURE_NAMES)
        proba = float(self.pipeline.predict_proba(frame)[0, 1])
        code = int(self.pipeline.predict(frame)[0])
        return {
            "label": "malignant" if code == 1 else "benign",
            "label_code": code,
            "probability_malignant": round(proba, 6),
            "model_version": self.model_version,
            "run_id": self.run_id,
            "positive_label": self.positive_label,
        }
