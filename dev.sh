#!/usr/bin/env bash
# Chạy backend (cổng 8000) và frontend (cổng 3000) cùng lúc. Ctrl+C để dừng cả hai.
set -euo pipefail
cd "$(dirname "$0")"
( cd backend && { source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate; } && exec uvicorn app.main:app --port 8000 ) &
BE=$!
trap 'kill $BE 2>/dev/null || true' EXIT
cd frontend && npm run dev
