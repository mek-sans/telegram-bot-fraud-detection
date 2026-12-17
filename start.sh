#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8000}"
export PREDICTION_API_URL="${PREDICTION_API_URL:-http://127.0.0.1:${PORT}}"

# Start FastAPI prediction service in the background.
.venv/bin/uvicorn src.prediction_api.main:app --host 0.0.0.0 --port "${PORT}" &
API_PID=$!

cleanup() {
    kill "${API_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait for the API to accept connections before starting the Telegram bot.
for _ in $(seq 1 30); do
    if .venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=1)" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

# Run the Telegram bot in the foreground.
.venv/bin/python -m src.telegram_bot.main
