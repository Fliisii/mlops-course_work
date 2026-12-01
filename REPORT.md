# REPORT — материалы для сдачи

Отчёт по курсовому проекту «Операционализация моделей машинного обучения».
Тема: табличная бинарная классификация (WDBC) с полным ML-ops-циклом.

## 1. Репозиторий, tag и commit

- **Ссылка на репозиторий:** `___URL___` (заполнить после push; основная ветка `main`).
- **Итоговый Git tag:** `v1.0.0` (аннотированный, указывает на финальный коммит `main`).
- **Полный commit SHA:** `git rev-parse v1.0.0^{commit}` (аннотация тега однозначно
  фиксирует код + конфигурацию + версию модели `1.0.0`).
- Рабочая директория на момент тега не содержит незакоммиченных изменений
  (`git status` чист).

## 2. Идентификаторы эксперимента, данных и модели

| Что | Идентификатор |
|---|---|
| MLflow experiment | `breast_cancer` (filestore `./mlruns`) |
| Лучший эксперимент (итог) | `random_forest`, run_id `22b8ae633d94432e8749a31885f17790` |
| Эксперимент 2 | `logistic_regression`, run_id `e8e2b3b02d20417b911913154da0d40c` |
| Эксперимент 3 | `hist_gradient_boosting`, run_id `8e596489de5a4397805654f1c87a4555` |
| Версии данных | DVC-стадии `preprocess_v1` → `data/processed/v1`, `preprocess_v2` → `data/processed/v2` |
| Источник (sha256) | ZIP `bc154869…05d3af`, `wdbc.data` `d606af41…695f4a` |
| Model artifact | `models/model.joblib` (+ `models/metadata.json`), версия `1.0.0` |

Параметры каждого эксперимента — в `configs/train.yaml`; метрики val/test — в
`MODEL_CARD.md`. По `run_id` в MLflow доступны параметры, метрики, `git_commit` и
sha256 данных. `mlruns/` и `model.joblib` намеренно **не** в Git (крупные артефакты,
по требованию рубрики) и **воспроизводятся** одной командой:

```bash
make train                       # или preprocess.py --version v1/v2 + train.py
uv run mlflow ui --backend-store-uri ./mlruns --port 5000   # посмотреть эксперименты
```

## 3. Соответствие обязательным критериям (80)

| Раздел рубрики | Баллы | Реализация |
|---|---:|---|
| 3.1 Git и окружение | 10 | осмысленная история, фича-ветки смержены в `main` через `--no-ff` (имитация MR), `.gitignore`, `pyproject.toml`+`uv.lock`, Python 3.11 (`.python-version`), тег `v1.0.0` |
| 3.2 Docker | 15 | `python:3.11.18-slim` (фикс. версия), uv по `uv.lock`, non-root `app`, `.dockerignore`, HEALTHCHECK; `/health`+`/predict`+`/docs` в контейнере; smoke `scripts/smoke.sh` |
| 3.3 Данные и эксперименты | 15 | 3 эксперимента (MLflow: params/metrics/git+sha256), 2 версии данных (DVC) + checksum, единый сплит seed=42, test однократно, выбор по val_roc_auc, артефакт `model.joblib` |
| 3.4 Инференс и тесты | 15 | FastAPI + Pydantic-схемы, пример запроса, 422 на неверном входе, версия модели в ответе, parity препроцессинга, stateless; pytest 26 тестов (health/predict/ошибка/схема/preprocess/config), порог coverage 80% |
| 3.5 Конфигурация и секреты | 10 | секции `train`/`inference` (YAML), env для значений среды, `.env.example` без секретов, проверка обязательных (placeholder run_id → ошибка), переносимые пути, params в эксперименте |
| 3.6 Документация | 10 | `README.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, схема `docs/architecture.md` (ML-процесс + CI) |
| 3.7 Материалы сдачи | 5 | этот отчёт + tag/SHA + идентификаторы + демо-сценарий (см. §5) |

**Проверено командами на текущем коммите:**
- чистый клон → `uv sync --extra dev` → `pytest`: **26 passed, coverage 83.92%**;
- `ruff check` + `ruff format --check`: **OK**;
- `docker build` + `scripts/smoke.sh`: **PASS** (health ok, predict с model_version,
  неверный запрос → 4xx, `/docs` 200);
- живой сервис: `/health` и `/predict` вернули реальные значения (см. README §6);
- скан tracked-файлов на секреты/ключи/большие бинарники: **чисто**.

## 4. Дополнительные компоненты (зачёт до 20)

| Компонент | Баллы | Реализация |
|---|---:|---|
| 4.1 CI (GitHub Actions) | до 10 | `.github/workflows/ci.yml`: lint → test (coverage≥80, артефакты) → docker build (тег=SHA) только после зелёных → smoke `/health`; PR+main+тег, без дублей, без секретов |
| 4.5 UI (Gradio) | до 10 | `scripts/ui.py` вызывает документированный API (`/health`,`/predict`), показывает версию модели, ошибки; модель в UI не дублируется |

Засчитываются два лучших: **CI** и **UI**.

## 5. Демо-сценарий (1–3 минуты)

Видео записывается студентом (агент видео не создаёт). План съёмки — команды и то,
что показать:

1. **Сборка/получение образа**
   `make train && make build` → показать тег `bc-ml-service:1.0.0` и `:<sha>`
   (`docker images`).
2. **Запуск сервиса одной командой**
   `make run` (uvicorn на :8000).
3. **Успешный `/health`**
   `curl http://127.0.0.1:8000/health` → `status ok`, `model_loaded true`,
   `model_version 1.0.0`.
4. **Корректный `/predict`**
   curl из README §6 → `{"label":"malignant", …, "probability_malignant":0.963333,
   "model_version":"1.0.0"}`.
5. **Ошибочный запрос → контролируемый ответ**
   `curl -i` с `{"features":[1,2,3]}` → **HTTP 422** с текстом схемы.
   Опционально открыть `/docs`.
6. (по желанию) UI: `make ui` → Gradio :7860 → «Предсказать».

## 6. Чек-лист перед сдачей

- [x] tag `v1.0.0` указывает на нужный коммит `main`;
- [x] рабочая директория чиста (нет незакоммиченных правок);
- [x] новый clone восстанавливается по инструкции (проверено);
- [x] тесты проходят (26, coverage 83.92%);
- [x] Docker собирается без локальных файлов автора; модель кладётся в контекст через `make train`;
- [x] контейнер отвечает на `/health` и `/predict` (smoke PASS);
- [x] версия модели определяется из ответа/метаданных;
- [x] три эксперимента и две версии данных доступны (MLflow/DVC + этот отчёт);
- [x] в Git/image/логах нет секретов (проверено сканом);
- [ ] ссылка на репозиторий и URL в §1 заполнены после push;
- [ ] демо-видео 1–3 мин записано и относится к тегу `v1.0.0`.
