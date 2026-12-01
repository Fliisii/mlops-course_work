from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.features import FEATURE_NAMES
from pipeline.model import build_pipeline, load_pipeline, save_pipeline


@pytest.fixture
def toy_data():
    rng = np.random.RandomState(1)
    X = pd.DataFrame(rng.rand(50, len(FEATURE_NAMES)), columns=FEATURE_NAMES)
    y = pd.Series((rng.rand(50) > 0.5).astype(int))
    return X, y


@pytest.mark.parametrize("kind", ["logreg", "random_forest", "hgb"])
def test_all_model_kinds_fit_and_predict(kind, toy_data):
    X, y = toy_data
    params = {"max_iter": 2000} if kind == "logreg" else {"n_estimators": 20, "random_state": 0}
    if kind == "hgb":
        params = {"max_iter": 20, "random_state": 0}
    pipe = build_pipeline(kind, params, select_k=10)
    pipe.fit(X, y)
    assert pipe.predict(X).shape[0] == len(y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.min() >= 0.0 and proba.max() <= 1.0


def test_unknown_model_kind_raises():
    with pytest.raises(ValueError):
        build_pipeline("does_not_exist", {})


def test_save_and_load_roundtrip(tmp_path, toy_data):
    X, y = toy_data
    pipe = build_pipeline("logreg", {"max_iter": 2000}, select_k=10)
    pipe.fit(X, y)
    p = save_pipeline(pipe, tmp_path / "m.joblib")
    loaded = load_pipeline(p)
    assert np.array_equal(loaded.predict(X), pipe.predict(X))
