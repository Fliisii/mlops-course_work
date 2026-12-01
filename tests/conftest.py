"""Фикстуры тестов. Модель обучается на лету на синтетике — тесты герметичны."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.features import FEATURE_NAMES  # noqa: E402
from pipeline.model import build_pipeline  # noqa: E402


@pytest.fixture
def trained_config(tmp_path) -> Path:
    rng = np.random.RandomState(0)
    X = rng.rand(80, len(FEATURE_NAMES))
    y = ((X[:, 0] + X[:, 1]) > 1.0).astype(int)
    Xdf = pd.DataFrame(X, columns=FEATURE_NAMES)
    pipe = build_pipeline("logreg", {"max_iter": 2000}, select_k=10)
    pipe.fit(Xdf, pd.Series(y))

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)
    cfg = tmp_path / "inference.yaml"
    cfg.write_text(
        "preprocess_version: v1\n"
        "positive_label: malignant\n"
        "model:\n"
        "  run_id: test-run-abc123\n"
        f"  path: {model_path}\n"
        "  version: test-1.0.0\n",
        encoding="utf-8",
    )
    return cfg


@pytest.fixture
def client(trained_config):
    from fastapi.testclient import TestClient

    from pipeline.api import create_app

    with TestClient(create_app(trained_config)) as c:
        yield c


@pytest.fixture
def valid_features() -> list[float]:
    rng = np.random.RandomState(7)
    return [round(float(v), 4) for v in rng.rand(len(FEATURE_NAMES))]
