#!/usr/bin/env bash
# Smoke-проверка собранного образа: /health, корректный /predict, ошибочный /predict.
# Используется локально (make smoke) и в CI.
set -euo pipefail

IMAGE="${IMAGE:-bc-ml-service:1.0.0}"
HOST_PORT="${HOST_PORT:-8000}"
NAME="bc-smoke-$$"
EXAMPLE='{"features":[17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]}'

cleanup() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[smoke] запуск контейнера из $IMAGE ..."
docker run -d --rm --name "$NAME" -p "${HOST_PORT}:8000" "$IMAGE" >/dev/null

ready=""
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${HOST_PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
[ -n "$ready" ] || { echo "[smoke] FAIL: /health не поднялся"; exit 1; }

echo "[smoke] /health:"; curl -fsS "http://127.0.0.1:${HOST_PORT}/health"; echo

echo "[smoke] /predict (корректный):"
P=$(curl -fsS -X POST "http://127.0.0.1:${HOST_PORT}/predict" \
      -H 'content-type: application/json' -d "$EXAMPLE")
echo "$P"
echo "$P" | grep -q '"model_version"' || { echo "[smoke] FAIL: нет model_version"; exit 1; }

echo "[smoke] /predict (некорректный -> ожидаем 4xx):"
CODE=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:${HOST_PORT}/predict" \
      -H 'content-type: application/json' -d '{"features":[1,2,3]}')
[ "$CODE" -ge 400 ] && [ "$CODE" -lt 500 ] || { echo "[smoke] FAIL: код $CODE, ожидался 4xx"; exit 1; }
echo "[smoke] код ошибки = $CODE (OK)"

echo "[smoke] /docs:"
DC=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${HOST_PORT}/docs")
[ "$DC" = "200" ] || { echo "[smoke] FAIL: /docs=$DC"; exit 1; }

echo "[smoke] PASS"
