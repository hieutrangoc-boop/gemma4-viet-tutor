#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
DEFAULT_MODEL="${DEFAULT_MODEL:-gemma4:e4b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

# Friendly non-blocking Ollama check (UI still launches with setup guidance if offline)
if command -v curl >/dev/null 2>&1; then
  if curl -sf --max-time 2 "${OLLAMA_BASE_URL%/}/api/tags" >/tmp/co_an_tags.json 2>/dev/null; then
    if ! grep -q "\"${DEFAULT_MODEL}" /tmp/co_an_tags.json 2>/dev/null; then
      echo "Note: Ollama is running, but '${DEFAULT_MODEL}' wasn't detected yet."
      echo "      Pull it with: ollama pull ${DEFAULT_MODEL}"
    fi
    rm -f /tmp/co_an_tags.json
  else
    echo "Note: Ollama doesn't appear to be running at ${OLLAMA_BASE_URL}."
    echo "      Start it in another terminal with: ollama serve"
    echo "      Then pull the model with:         ollama pull ${DEFAULT_MODEL}"
    rm -f /tmp/co_an_tags.json
  fi
fi

# Create virtualenv and install dependencies if needed
if [[ ! -x ".venv/bin/python" ]]; then
  if command -v uv >/dev/null 2>&1; then
    echo "Creating virtual environment with uv..."
    uv venv .venv
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    echo "Creating virtual environment with python3..."
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r requirements.txt
  fi
fi

echo ""
echo "Starting Cô An (Gemma 4 Vietnamese → English Voice Tutor)..."
echo "Open http://${HOST}:${PORT} in Chrome, Edge, or Safari for voice input."
echo ""

exec .venv/bin/uvicorn app.main:app --host "$HOST" --port "$PORT"
