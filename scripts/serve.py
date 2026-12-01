#!/usr/bin/env python
"""Запуск HTTP-сервиса (uvicorn) с параметрами из окружения."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn  # noqa: E402

from pipeline.config import get_env  # noqa: E402


def main() -> None:
    env = get_env()
    uvicorn.run("pipeline.api:app", host=env.host, port=env.port, reload=False)


if __name__ == "__main__":
    main()
