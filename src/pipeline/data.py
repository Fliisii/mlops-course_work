"""Загрузка, сверка целостности, разбивка и версии данных.

Единое правило сплита определяется конфигом train.yaml. test-выборка нигде не
используется для подбора гиперпараметров — только для финальной оценки.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .features import (
    FEATURE_NAMES,
    RAW_FILENAME,
    SHA256_DATA,
    SHA256_ZIP,
    SOURCE_URL,
    TARGET_NAME,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw(raw_path: Path | str) -> Path:
    """Скачать датасет UCI и положить wdbc.data в raw_path. Сверить sha256.

    Если файл уже есть и его контрольная сумма совпадает — повторная загрузка
    не нужна (идемпотентно).
    """
    raw_path = Path(raw_path)
    if raw_path.exists() and sha256_file(raw_path) == SHA256_DATA:
        return raw_path

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as resp:  # noqa: S310 (HTTPS)
        payload = resp.read()
    zip_sha = hashlib.sha256(payload).hexdigest()
    if zip_sha != SHA256_ZIP:
        raise ValueError(
            f"sha256 архива не совпал: ожидался {SHA256_ZIP}, получен {zip_sha}"
        )

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        data = zf.read(RAW_FILENAME)

    file_sha = hashlib.sha256(data).hexdigest()
    if file_sha != SHA256_DATA:
        raise ValueError(
            f"sha256 {RAW_FILENAME} не совпал: ожидался {SHA256_DATA}, получен {file_sha}"
        )
    raw_path.write_bytes(data)
    return raw_path


def load_dataframe(raw_path: Path | str) -> tuple[pd.DataFrame, pd.Series]:
    """Прочитать wdbc.data -> (X: 30 числовых признаков, y: 0/1, где 1=malignant)."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Нет сырых данных: {raw_path}. Запустите load_data.")
    cols = ["id", "diagnosis"] + FEATURE_NAMES
    df = pd.read_csv(raw_path, header=None, names=cols)
    if df[FEATURE_NAMES].isna().any().any():
        raise ValueError("В признаках обнаружены пропуски — ожидалось их отсутствие")
    y = (df["diagnosis"].str.strip() == "M").astype(int).rename(TARGET_NAME)
    X = df[FEATURE_NAMES].astype(float).reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y


def stratified_split(X: pd.DataFrame, y: pd.Series, *, test_size: float,
                     val_size: float, random_state: int,
                     stratify: bool = True) -> dict[str, tuple]:
    """train/val/test с единым правилом разбиения (стратификация по классу).

    Возвращает dict с ключами train/val/test, каждый = (X, y).
    """
    from sklearn.model_selection import train_test_split

    strat = y if stratify else None
    # Сначала отделяем test, остальное делим на train/val.
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )
    rel_val = val_size / (1.0 - test_size)
    strat_tmp = y_tmp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, random_state=random_state, stratify=strat_tmp
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def balance_classes(X: pd.DataFrame, y: pd.Series, random_state: int) -> tuple:
    """Undersample большинства до минимального класса (для train-сплита)."""
    counts = y.value_counts()
    minority = int(counts.min())
    rng = np.random.RandomState(random_state)
    idx = []
    for label in counts.index:
        class_idx = y.index[y == label].to_numpy()
        if len(class_idx) <= minority:
            idx.extend(class_idx.tolist())
        else:
            idx.extend(rng.choice(class_idx, minority, replace=False).tolist())
    idx = sorted(idx)
    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


def apply_version(split: dict[str, tuple], version: str,
                  random_state: int) -> dict[str, tuple]:
    """Вернуть сплит по версии данных.

    v1: как есть (полный train).
    v2: train сбалансирован undersampling'ом; val/test не меняются (честное сравнение).
    """
    if version == "v1":
        return split
    if version == "v2":
        Xtr, ytr = split["train"]
        Xtr_b, ytr_b = balance_classes(Xtr, ytr, random_state)
        out = dict(split)
        out["train"] = (Xtr_b, ytr_b)
        return out
    raise ValueError(f"Неизвестная версия данных: {version}")


def save_processed(split: dict[str, tuple], out_dir: Path | str) -> None:
    """Сохранить train/val/test в CSV для версионирования DVC."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, (X, y) in split.items():
        frame = X.copy()
        frame[TARGET_NAME] = y.values
        frame.to_csv(out_dir / f"{part}.csv", index=False)


def load_processed(part: str, version: str, processed_root: Path | str) -> tuple:
    """Загрузить сохранённую версию данных для обучения/оценки."""
    path = Path(processed_root) / version / f"{part}.csv"
    frame = pd.read_csv(path)
    y = frame.pop(TARGET_NAME)
    X = frame[FEATURE_NAMES].astype(float)
    return X.reset_index(drop=True), y.reset_index(drop=True)
