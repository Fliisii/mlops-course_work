"""Сборка, сохранение и загрузка модели.

Pipeline (StandardScaler -> SelectKBest -> классификатор) сохраняется целиком,
поэтому HTTP-сервис использует ровно тот же препроцессинг, что и обучение.
"""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _estimator(kind: str, params: dict):
    if kind == "logreg":
        return LogisticRegression(**params)
    if kind == "random_forest":
        return RandomForestClassifier(**params)
    if kind == "hgb":
        return HistGradientBoostingClassifier(**params)
    raise ValueError(f"Неизвестный тип модели: {kind}")


def build_pipeline(kind: str, params: dict, select_k: int | None = 20) -> Pipeline:
    steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
    if select_k:
        steps.append(("select", SelectKBest(f_classif, k=select_k)))
    steps.append(("model", _estimator(kind, params)))
    return Pipeline(steps)


def save_pipeline(pipe: Pipeline, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path


def load_pipeline(path: Path | str) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Артефакт модели не найден: {path}")
    return joblib.load(path)
