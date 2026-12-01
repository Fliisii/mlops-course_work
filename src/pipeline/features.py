"""Канонические метаданные датасета UCI WDBC и константы источника."""

from __future__ import annotations

# Источник: UCI Machine Learning Repository, dataset id 17 (WDBC).
# Лицензия UCI: CC BY 4.0. Пропусков нет, 32 поля: id, diagnosis, 30 признаков.
SOURCE_NAME = "UCI ML Repository — Wisconsin Diagnostic Breast Cancer (WDBC)"
SOURCE_ID = "17"
SOURCE_URL = "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip"
LICENSE = "CC BY 4.0"

RAW_FILENAME = "wdbc.data"
# sha256 проверены на момент подготовки проекта (см. DATASET_CARD.md).
SHA256_ZIP = "bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af"
SHA256_DATA = "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a"

# 30 вещественных признаков (порядок как в wdbc.data).
# Группы: mean_* (средние), *_error (std error), worst_* (худшие значения).
FEATURE_NAMES: list[str] = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
    "error_radius",
    "error_texture",
    "error_perimeter",
    "error_area",
    "error_smoothness",
    "error_compactness",
    "error_concavity",
    "error_concave_points",
    "error_symmetry",
    "error_fractal_dimension",
    "worst_radius",
    "worst_texture",
    "worst_perimeter",
    "worst_area",
    "worst_smoothness",
    "worst_compactness",
    "worst_concavity",
    "worst_concave_points",
    "worst_symmetry",
    "worst_fractal_dimension",
]

TARGET_NAME = "target"  # 1 = malignant, 0 = benign

# Описание признаков для документации / DATASET_CARD.
FEATURE_GROUPS = {
    "mean": "средние значения по ядру клетки",
    "error": "стандартная ошибка (разброс) этих значений",
    "worst": "наихудшие (наибольшие) значения — самые атипичные клетки",
}
BASE_MEASUREMENTS = {
    "radius": "радиус (размер ядра)",
    "texture": "текстура (вариация серого уровня)",
    "perimeter": "периметр",
    "area": "площадь",
    "smoothness": "гладкость контура",
    "compactness": "компактность (perimeter^2/area)",
    "concavity": "вогнутость контура",
    "concave_points": "число точек вогнутости",
    "symmetry": "симметрия",
    "fractal_dimension": "фрактальная размерность (шероховатость)",
}
