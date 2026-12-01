#!/usr/bin/env python
"""Gradio UI. Интерфейс обращается к HTTP-API сервиса (не дублирует модель).

Связь: UI --(POST /predict, GET /health)--> FastAPI --> итоговый MLflow-артефакт.
Запуск: make ui (или python scripts/ui.py). Нужен запущенный сервис (make serve
или docker run) и SERVICE_URL (по умолчанию http://127.0.0.1:8000).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402
import httpx  # noqa: E402

from pipeline.schemas import EXAMPLE_FEATURES  # noqa: E402

SERVICE_URL = os.environ.get("SERVICE_URL", "http://127.0.0.1:8000").rstrip("/")


def check_health() -> str:
    try:
        r = httpx.get(f"{SERVICE_URL}/health", timeout=10)
        r.raise_for_status()
        h = r.json()
        if h.get("model_loaded"):
            return f"Сервис OK ({SERVICE_URL}) · модель {h['model_version']} · run {h['run_id']}"
        return f"Сервис отвечает, но модель не загружена: {h.get('detail')}"
    except Exception as exc:  # noqa: BLE001
        return f"Сервис недоступен по {SERVICE_URL}: {exc}. Запустите 'make serve' или контейнер."


def predict(features_text: str) -> tuple[str, str]:
    try:
        features = json.loads(features_text)
    except json.JSONDecodeError as exc:
        return f"Ошибка разбора JSON: {exc}", ""
    try:
        r = httpx.post(f"{SERVICE_URL}/predict", json={"features": features}, timeout=30)
    except Exception as exc:  # noqa: BLE001
        return f"Сервис недоступен: {exc}", ""
    if r.status_code != 200:
        detail = r.json() if "json" in r.headers.get("content-type", "") else r.text
        return (
            f"Сервис вернул HTTP {r.status_code}: {json.dumps(detail, ensure_ascii=False)}",
            "",
        )
    d = r.json()
    return json.dumps(d, ensure_ascii=False, indent=2), d.get("model_version", "")


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Breast Cancer Inference UI") as demo:
        gr.Markdown(
            "## Классификация Breast Cancer (WDBC)\n"
            f"UI обращается к inference-API по адресу `{SERVICE_URL}` "
            "(`/predict`, `/health`). Модель не встроена в интерфейс — она живёт "
            "в сервисе."
        )
        status = gr.Textbox(label="Статус сервиса", interactive=False)
        inp = gr.Textbox(
            label="30 числовых признаков (JSON-массив)",
            value=json.dumps(EXAMPLE_FEATURES),
            lines=4,
        )
        with gr.Row():
            btn = gr.Button("Предсказать", variant="primary")
            ref = gr.Button("Проверить /health")
        out = gr.Textbox(label="Ответ /predict", lines=10, interactive=False)
        ver = gr.Textbox(label="Версия модели", interactive=False)

        ref.click(check_health, outputs=status)
        btn.click(predict, inputs=inp, outputs=[out, ver])
        demo.load(check_health, outputs=status)
    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name=os.environ.get("UI_HOST", "0.0.0.0"),
        server_port=int(os.environ.get("UI_PORT", "7860")),
    )
