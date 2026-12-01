# Единый вход для команд проекта (использует uv).
# Требуется установленный uv (https://docs.astral.sh/uv/).

VERSION := 1.0.0
SHA := $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
IMAGE := bc-ml-service

UV := uv

.PHONY: help install lint format data train test serve ui build run smoke clean

help:
	@echo "install  - восстановить окружение (uv sync с extras dev/train/ui)"
	@echo "data     - подготовить данные и 2 версии через DVC (dvc repro)"
	@echo "train    - 3 эксперимента в MLflow + выбор модели + артефакт + patch inference.yaml"
	@echo "test     - pytest с coverage (порог 80%)"
	@echo "lint     - ruff check + проверка формата"
	@echo "serve    - локальный запуск HTTP-сервиса (:8000)"
	@echo "ui       - запуск Gradio UI (/:7860), обращается к /predict"
	@echo "build    - собрать Docker image ($(IMAGE):$(VERSION) и :$(SHA))"
	@echo "run      - запустить контейнер на :8000"
	@echo "smoke    - smoke-проверка запущенного образа (/health, /predict, ошибка)"
	@echo "clean    - удалить кэш/артефакты (данные, модели, mlruns, venv)"

install:
	$(UV) sync --extra dev --extra train --extra ui

lint:
	$(UV) run ruff check src scripts tests configs
	$(UV) run ruff format --check src scripts tests

format:
	$(UV) run ruff format src scripts tests

data:
	$(UV) run dvc repro

train: data
	$(UV) run python scripts/train.py

test:
	$(UV) run pytest

serve:
	$(UV) run python scripts/serve.py

ui:
	$(UV) run --extra ui python scripts/ui.py

build:
	docker build -t $(IMAGE):$(VERSION) -t $(IMAGE):$(SHA) .

run:
	docker run --rm -p 8000:8000 $(IMAGE):$(VERSION)

smoke:
	IMAGE=$(IMAGE):$(VERSION) bash scripts/smoke.sh

clean:
	rm -rf .venv .pytest_cache .ruff_cache coverage.xml .coverage
	rm -rf data/raw data/processed models mlruns
	$(UV) run dvc gc -a -c 2>/dev/null || true
