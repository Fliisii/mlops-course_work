# Breast Cancer ML Service

Учебный курсовой проект по **операционализации моделей машинного обучения**.
Задача — табличная бинарная классификация (данные WDBC: злокачественное /
доброкачественное образование), но главное — **воспроизводимость** полного пути:
версионированные данные → обученная и отслеженная модель → HTTP-сервис в Docker →
тесты, CI и UI.

- **Данные:** UCI WDBC (id 17), CC BY 4.0 — см. [DATASET_CARD.md](DATASET_CARD.md).
- **Модель-итог:** RandomForest (выбрана по validation ROC-AUC) — см. [MODEL_CARD.md](MODEL_CARD.md).
- **Схема процесса:** [docs/architecture.md](docs/architecture.md).

| Компонент | Инструмент |
|---|---|
| Окружение и зависимости | Python 3.11, `uv` (`pyproject.toml` + `uv.lock`) |
| Версионирование данных | **DVC** (`dvc.yaml`, `dvc.lock`) |
| Учёт экспериментов и модель | **MLflow** (`mlruns/`, артефакт `model.joblib`) |
| Инференс-сервис | **FastAPI** + Pydantic (`/health`, `/predict`, `/docs`) |
| Контейнеризация | **Docker** (multi-stage, non-root, HEALTHCHECK) |
| Тесты | **pytest** + coverage (порог 80%) |
| CI | **GitHub Actions** (`.github/workflows/ci.yml`) |
| UI | **Gradio** (обращается к HTTP-API) |

---

## 1. Требования к окружению

- Git;
- [uv](https://docs.astral.sh/uv/) ≥ 0.13 (ставит Python 3.11 по `.python-version`);
- Docker + Docker Compose не обязателен (для сборки образа нужен `docker`);
- `curl` и `bash` — для smoke-скрипта.

Проверка: `uv --version && docker --version`.

## 2. Установка и восстановление зависимостей

```bash
git clone <URL_РЕПОЗИТОРИЯ>
cd breast-cancer-ml-service
uv sync --extra dev --extra train --extra ui   # то же, что make install
```

- `pyproject.toml` — прямой зависимости, `uv.lock` — точные зафиксированные версии;
- поддерживаемая версия Python указана в `.python-version` (3.11) и
  `requires-python = ">=3.11,<3.13"`;
- extras: `dev` (pytest, ruff, httpx), `train` (mlflow, dvc), `ui` (gradio, httpx).

### Настройки и секреты

Скопируйте шаблон и при необходимости отредактируйте:

```bash
cp .env.example .env
```

- Значения, зависящие от среды (пути, `MLFLOW_TRACKING_URI`, `HOST`, `PORT`,
  `MODEL_VERSION`), читаются из окружения (`src/pipeline/config.py`);
- **обязательных секретов нет** — все переменные имеют безопасные умолчания;
- `.env` и любые токены **не попадают** в Git, Docker-образ и логи (см. `.gitignore`,
  `.dockerignore`); `MLFLOW_TOKEN` / `DVC_REMOTE` закомментированы в `.env.example`
  как подсказка, где задавать секреты через окружение;
- параметры обучения/инференса — в YAML: [`configs/train.yaml`](configs/train.yaml),
  [`configs/inference.yaml`](configs/inference.yaml) (секции **train** и **inference**);
- пути относительные (от корня проекта), не привязаны к машине автора;
- незаполненный `model.run_id` (placeholder) даёт понятную ошибку при старте.

## 3. Получение данных и двух версий (DVC)

```bash
make data                 # = uv run dvc repro (стадии load_raw, preprocess_v1, preprocess_v2)
```

Или по шагам (без DVC-удалённого хранилища, по контрольным суммам):

```bash
uv run python scripts/load_data.py             # скачать ZIP, проверить sha256, извлечь wdbc.data
uv run python scripts/preprocess.py --version v1
uv run python scripts/preprocess.py --version v2
```

- **v1** — данные «как есть» (train 369: 138 malignant / 231 benign);
- **v2** — **баланс train 50/50** (андерсэмплинг мажоритарного класса до 276 строк;
  `val`/`test` не меняются — сравнение корректно);
- источник, лицензия (CC BY 4.0) и sha256 — в [DATASET_CARD.md](DATASET_CARD.md);
- разбиение единое и детерминированное: `test_size=0.20`, `val_size=0.15`,
  `random_state=42`, `stratify=true`; **test не участвует в подборе**.

## 4. Обучение и воспроизведение эксперимента (MLflow)

```bash
make train                # = preprocess (через dvc) + python scripts/train.py
```

Что происходит (`scripts/train.py`):

1. 3 **сравнимых** эксперимента на одном сплите/препроцессинге/метриках:
   `logistic_regression`, `random_forest`, `hist_gradient_boosting`;
2. в MLflow для каждого лога: **параметры**, **валидационные метрики**,
   **git_commit** и **sha256** данных → по `run_id` воспроизводимы код/данные/метрики;
3. выбор лучшей модели по **`val_roc_auc`** (не по test);
4. **однократная** оценка по test только выбранной модели, тег `selected=true`;
5. ablation: тот же logreg на данных **v1** (эффект версии данных);
6. сохранение артефакта `models/model.joblib` + `models/metadata.json` и автозапись
  `run_id`/`version` в `configs/inference.yaml`.

Результат сравнения (validation):

| Модель | val ROC-AUC |
|---|---:|
| logistic_regression | 0.9919 |
| **random_forest (итог)** | **0.9936** |
| hist_gradient_boosting | 0.9913 |

Итоговая **test** оценка: ROC-AUC **0.997**, balanced accuracy **0.964**
(подробно и с метриками — в [MODEL_CARD.md](MODEL_CARD.md)).

Посмотреть эксперименты локально:

```bash
uv run mlflow ui --backend-store-uri ./mlruns --port 5000
```

## 5. Тесты

```bash
make test                 # = uv run pytest
```

- `pytest` с coverage; **порог покрытия 80%** (сейчас ~84%), `coverage.xml` для CI;
- наборы: `/health` (успех), `/predict` (успех на фиксированном примере),
  ошибка `/predict` на некорректном входе, схема ответа, preprocessing без внешней
  инфраструктуры (единицы), валидация конфигурации;
- тесты **герметичны**: обучают синтетическую модель во временной директории, Docker/MLflow
  для unit-тестов не нужны.

Проверка стиля: `make lint` (ruff check + format --check).

## 6. Инференс-сервис (FastAPI)

Локальный запуск:

```bash
make serve                # = uv run python scripts/serve.py  -> http://127.0.0.1:8000
```

Эндпоинты (Swagger — `http://127.0.0.1:8000/docs`):

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```
```json
{"status":"ok","model_loaded":true,"model_version":"1.0.0",
 "run_id":"22b8ae633d94432e8749a31885f17790","detail":null}
```

### `POST /predict` (корректный запрос — 30 признаков в каноническом порядке)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d '{"features":[17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]}'
```
```json
{"label":"malignant","label_code":1,"probability_malignant":0.963333,
 "model_version":"1.0.0","run_id":"22b8ae633d94432e8749a31885f17790",
 "positive_label":"malignant"}
```

### `POST /predict` (некорректный запрос — понятный клиентский код)

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' -d '{"features":[1,2,3]}'
# -> HTTP/1.1 422 Unprocessable Entity (схемы Pydantic: нужно ровно 30 признаков)
```

Контракт описан схемами (`src/pipeline/schemas.py`): ответ содержит версию модели и
`run_id`; препроцессинг сервиса = обучающему (тот же Pipeline); запросы **stateless**
— один вызов не меняет состояние модели для следующего.

## 7. Docker

`Dockerfile` — воспроизводимая multi-stage сборка на зафиксированном базовом образе
`python:3.11.18-slim`, uv зафиксирован (`ghcr.io/astral-sh/uv:0.13.11`),
зависимости по `uv.lock`, приложение работает **от непривилегированного user `app`**,
есть `HEALTHCHECK` и `.dockerignore` (данные, модели, `.env`, кэш не попадают в image).

```bash
# 1) обучить модель (кладёт models/model.joblib в build-контекст)
make train
# 2) собрать образ (теги :1.0.0 и :<git-sha>; latest НЕ единственный id)
make build
# 3) запустить сервис одной командой
make run                   # docker run --rm -p 8000:8000 bc-ml-service:1.0.0
# 4) smoke-проверка собранного образа (health + predict + ошибка + docs)
make smoke
```

Ручные команды эквивалентны:

```bash
docker build -t bc-ml-service:1.0.0 .
docker run --rm -p 8000:8000 bc-ml-service:1.0.0
IMAGE=bc-ml-service:1.0.0 bash scripts/smoke.sh
```

## 8. UI (Gradio)

```bash
make serve &               # сервис на :8000 (или запустите контейнер)
make ui                    # Gradio на http://127.0.0.1:7860
```

`SERVICE_URL` задаёт адрес API (по умолчанию `http://127.0.0.1:8000`), `UI_PORT`/`UI_HOST`
— адрес интерфейса. **Связь UI↔API↔модель:** Gradio только ходит в документированный
HTTP-API (`/health`, `/predict`) — модель в интерфейс не встроена; UI показывает
версию модели и дружелюбно выводит ошибки сервиса (422/не-JSON).

## 9. CI (GitHub Actions)

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) — отдельная схема в
[docs/architecture.md](docs/architecture.md). Запускается для **PR в `main`**,
**push в `main`** и **тега `v*`**, без дублей PR/push, с отменой устаревших запусков.

Jobs:
- **lint** — `ruff check` + `ruff format --check`;
- **test** — `pytest` с порогом coverage 80%, артефакты `coverage.xml` + junit-отчёт;
- **build** (нуждаются lint+test) — `uv sync` → preprocess → train → `docker build` с
  **тегом = commit SHA** → **smoke `/health`** на собранном образе.

Секретов в конфигурации и логах CI нет.

## 10. Структура репозитория

```
.
├── configs/            train.yaml (сплит, select_k, 3 эксперимента) + inference.yaml (run_id/model)
├── docs/architecture.md  схема ML-процесса и CI (Mermaid)
├── scripts/            load_data.py · preprocess.py · train.py · serve.py · smoke.sh · ui.py
├── src/pipeline/       config.py · features.py · data.py · model.py · schemas.py · inference.py · api.py
├── tests/              conftest.py + test_health/predict/errors/schemas/preprocess/config/model
├── .github/workflows/  ci.yml
├── .dvc/ dvc.yaml dvc.lock   версионирование данных
├── Dockerfile  .dockerignore  Makefile  pyproject.toml  uv.lock
├── .env.example  .gitignore  .python-version
├── README.md  MODEL_CARD.md  DATASET_CARD.md  REPORT.md
└── (игнорируются Git) data/raw data/processed models/ mlruns/ .venv/
```

## 11. Быстрый старт (всё вместе)

```bash
uv sync --extra dev --extra train --extra ui
make data && make train
make test && make lint
make build && make smoke
make ui                    # при запущенном make serve / контейнере
```

## 12. Раздел проверки (сдача)

Итоговый тег и SHA, ссылки на experiment/data-version/artifact, сценарий демо и
чек-лист соответствия рубрике — в **[REPORT.md](REPORT.md)**. Демо (1–3 мин)
показывает: сборка/получение образа → запуск сервиса → успешный `/health` →
корректный `/predict` → ошибочный запрос и контролируемый ответ.

## 13. Ограничения

Учебный проект. Модель **не медицинское изделие** и не ставит диагноз; метрики
получены на маленьком однородном датасете WDBC и не гарантированы на внешних данных
(см. риски в [MODEL_CARD.md](MODEL_CARD.md)).
