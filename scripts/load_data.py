#!/usr/bin/env python
"""DVC-стейдж: скачать датасет UCI WDBC и положить в data/raw (со сверкой sha256)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pipeline.config import get_env
from pipeline.data import ensure_raw
from pipeline.features import SHA256_DATA, SOURCE_ID, SOURCE_NAME


def main() -> None:
    env = get_env()
    raw_path = env.abs(env.data_dir) / "raw" / "wdbc.data"
    ensure_raw(raw_path)
    print(f"[load_data] источник: {SOURCE_NAME} (id {SOURCE_ID})")
    print(f"[load_data] файл: {raw_path.relative_to(env.abs('.'))}")
    print(f"[load_data] sha256={SHA256_DATA}")


if __name__ == "__main__":
    main()
