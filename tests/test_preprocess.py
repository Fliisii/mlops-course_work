from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.data import (
    apply_version,
    balance_classes,
    load_dataframe,
    stratified_split,
)
from pipeline.features import FEATURE_NAMES


def _toy():
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(200, len(FEATURE_NAMES)), columns=FEATURE_NAMES)
    y = pd.Series((X["mean_radius"] > 0.5).astype(int))
    return X, y


def test_split_sizes_and_reproducible():
    X, y = _toy()
    s = stratified_split(X, y, test_size=0.2, val_size=0.15, random_state=42)
    assert len(s["test"][0]) == 40
    assert len(s["val"][0]) == 30
    assert len(s["train"][0]) == 130
    s2 = stratified_split(X, y, test_size=0.2, val_size=0.15, random_state=42)
    assert s["train"][0].equals(s2["train"][0])  # единое правило разбиения


def test_balance_produces_half_positive():
    X, y = _toy()
    Xb, yb = balance_classes(X, y, random_state=1)
    assert int(yb.sum()) * 2 == len(yb)  # 50/50


def test_versions_differ_on_train_only():
    X, y = _toy()
    s = stratified_split(X, y, test_size=0.2, val_size=0.15, random_state=42)
    v1 = apply_version(s, "v1", 42)
    v2 = apply_version(s, "v2", 42)
    assert len(v2["train"][0]) <= len(v1["train"][0])
    assert v2["test"][0].equals(v1["test"][0])  # test одинаков между версиями


def test_unknown_version_raises():
    X, y = _toy()
    s = stratified_split(X, y, test_size=0.2, val_size=0.15, random_state=42)
    with pytest.raises(ValueError):
        apply_version(s, "v9", 42)


def test_load_dataframe_maps_diagnosis(tmp_path):
    rows = []
    labels = []
    for i in range(12):
        diag = "M" if i % 3 == 0 else "B"
        labels.append(1 if diag == "M" else 0)
        feats = ",".join(f"{i + j * 0.01:.4f}" for j in range(30))
        rows.append(f"{1000 + i},{diag},{feats}")
    p = tmp_path / "wdbc.data"
    p.write_text("\n".join(rows), encoding="utf-8")

    X, y = load_dataframe(p)
    assert X.shape == (12, 30)
    assert list(X.columns) == FEATURE_NAMES
    assert list(y) == labels  # M -> 1 (malignant), B -> 0
