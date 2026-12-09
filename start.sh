#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
FRONTEND_PORT="${PORT:-3000}"

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/backend/.venv/bin/uvicorn" app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting Next.js frontend on http://localhost:${FRONTEND_PORT} ..."
"$ROOT_DIR/frontend/node_modules/.bin/next" dev "$ROOT_DIR/frontend" -p "$FRONTEND_PORT"
