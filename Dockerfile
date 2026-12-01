# syntax=docker/dockerfile:1
#
# Воспроизводимая сборка. Базовый image зафиксирован по версии:
#   Python 3.11.18 на Debian 13 (trixie), multi-arch.
# Для строгой фиксации по digest (пример linux/arm64, локальная сборка):
#   FROM python:3.11.18-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

# ---------- Этап сборки: только runtime-зависимости, через uv по uv.lock ----------
FROM python:3.11.18-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY --from=ghcr.io/astral-sh/uv:0.13.11 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Без extras (train/dev/ui) и без установки самого пакета -> лёгкий набор зависимостей.
RUN uv sync --frozen --no-install-project

# ---------- Этап запуска: минимальный non-root runtime ----------
FROM python:3.11.18-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src PATH=/app/.venv/bin:/usr/local/bin:/usr/bin:/bin
# Приложение не от root.
RUN /usr/sbin/groupadd --system app \
    && /usr/sbin/useradd --system --gid app --home /app --shell /usr/sbin/nologin app
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
# Модель доставляется в image из build-контекста (см. README: команда `make train`).
COPY models/model.joblib ./models/model.joblib
COPY models/metadata.json ./models/metadata.json

USER app
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=6s --retries=3 \
  CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4).status==200 else 1)"

CMD ["python", "scripts/serve.py"]
