from __future__ import annotations

import pytest
from pydantic import ValidationError

from pipeline.config import (
    EnvSettings,
    TrainConfig,
    load_inference_config,
    load_train_config,
)


def test_train_config_valid():
    cfg = load_train_config()
    assert len(cfg.experiments) >= 3
    assert cfg.selection_metric in {"roc_auc", "balanced_accuracy"}
    assert 0 < cfg.split.test_size + cfg.split.val_size < 1


def test_inference_requires_real_run_id(tmp_path):
    cfg = tmp_path / "i.yaml"
    cfg.write_text(
        "model:\n  run_id: REPLACE_WITH_MLFLOW_RUN_ID\n"
        "  path: models/model.joblib\n  version: '1.0.0'\n",
        encoding="utf-8",
    )
    # Обязательное значение не заполнено -> понятная ошибка валидации.
    with pytest.raises(ValidationError) as exc:
        load_inference_config(cfg)
    assert "run_id" in str(exc.value)


def test_inference_missing_model_section(tmp_path):
    cfg = tmp_path / "i.yaml"
    cfg.write_text("preprocess_version: v1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_inference_config(cfg)


def test_env_defaults_are_portable():
    env = EnvSettings()
    assert str(env.data_dir) == "data"  # относительный путь, не абсолют автора
    assert env.port == 8000


def test_split_validation_rejects_bad_sizes():
    with pytest.raises(ValidationError):
        TrainConfig(
            split={"test_size": 0.6, "val_size": 0.6, "random_state": 1},
            preprocess_version="v1",
            experiments=[
                {"name": "a", "model": "logreg", "params": {}},
                {"name": "b", "model": "logreg", "params": {}},
                {"name": "c", "model": "logreg", "params": {}},
            ],
            selection_metric="roc_auc",
        )
