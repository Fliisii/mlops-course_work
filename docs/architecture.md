# Схема проекта

## 1. ML-процесс: от данных до HTTP-инференса

```mermaid
flowchart LR
    UCI["UCI WDBC (id 17)<br/>zip, sha256 проверен"]

    subgraph PREP["Подготовка данных (DVC)"]
        RAW["scripts/load_data.py<br/>ensure_raw: download + sha256"]
        PP["scripts/preprocess.py<br/>stratified split (seed=42)"]
        V1["data/processed/v1<br/>train 369 / val 86 / test 114"]
        V2["data/processed/v2<br/>train 276 (50/50) / val 86 / test 114"]
        RAW --> PP
        PP --> V1
        PP --> V2
    end

    UCI --> RAW

    subgraph TRAIN["Обучение (MLflow, scripts/train.py)"]
        PIPE["Pipeline: StandardScaler<br/>-> SelectKBest k=20 -> модель"]
        EXP["3 эксперимента:<br/>logreg / random_forest / hgb"]
        SELECT["Выбор по val_roc_auc<br/>-> random_forest"]
        TESTEVAL["Оценка по test (однократно)"]
        V2 --> EXP --> PIPE --> SELECT --> TESTEVAL
        V1 -. ablation .-> EXP
    end

    SELECT --> ART["models/model.joblib<br/>+ models/metadata.json"]

    subgraph SERVE["Инференс (FastAPI)"]
        SVC["pipeline.inference.ModelService<br/>load model.joblib"]
        API["GET /health | POST /predict | /docs"]
        ART --> SVC --> API
    end

    API --> UI["Gradio UI (scripts/ui.py)<br/>httpx -> /health, /predict"]
    API --> DOCKER["Docker image (python:3.11.18-slim,<br/>non-root, HEALTHCHECK)"]

    classDef store fill:#eef,stroke:#88a;
    class V1,V2,ART store;
```

Ключевая инварианта: **один и тот же sklearn-Pipeline** сохраняется в `model.joblib`
и загружается сервисом — препроцессинг в продакшене идентичен обучающему.

## 2. CI-конвейер (GitHub Actions, `.github/workflows/ci.yml`)

Запускается для PR в `main`, push в `main` и тега `v*`.

```mermaid
flowchart LR
    PR["pull_request -> main"] --> L
    PUSH["push -> main / tag v*"] --> L
    L["lint<br/>ruff check + format --check"]
    T["test<br/>pytest, coverage >= 80%"]
    L --> B
    T --> B
    B["build (needs lint+test)<br/>preprocess -> train -> docker build<br/>tag = commit SHA"]
    B --> S["smoke<br/>start container -> /health"]
    S --> ART2["coverage-report artifact<br/>(coverage.xml + junit)"]

    classDef job fill:#efe,stroke:#8a8;
    class L,T,B,S job;
```

Секреты в CI не используются (все значения окружения имеют безопасные умолчания
или приходят через переменные окружения). Docker собирается **только после**
зелёных `lint` и `test`.
