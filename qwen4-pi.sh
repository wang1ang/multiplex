#!/usr/bin/env bash
# Qwen4-35B-A3B on local multiplex, used like `edge0`:
#   qwen4m [pi flags]   start the server if needed, then open pi on it
#   qwen4m off          stop the server (frees ~22 GB)
# The server outlives pi, so reopening pi skips the model load.
#   env: QWEN4_PORT (8001; 8000 is Docker's), QWEN4_CTX (131072)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${QWEN4_PORT:-8001}"
CTX="${QWEN4_CTX:-131072}"
# 4bit body + 8bit n-gram table (served from SSD), drafted by DFlash2.
# DFlash turns multiplex's prefix cache off: every turn prefills in full.
MODEL="Qwen4-35B-A3B-4bit-ple8"
DRAFT="$HOME/models/drafters/Qwen4-35B-A3B-Dflash2"
LOG="$HOME/.cache/multiplex/qwen4-server.log"
URL="http://127.0.0.1:$PORT/v1/models"
MATCH="multiplex.server .*--port $PORT( |$)"

case "${1:-}" in
  off)
    if pkill -f "$MATCH"; then echo "[qwen4 server on :$PORT stopped]"
    else echo "[no qwen4 server on :$PORT]"; fi
    exit 0 ;;
  ''|-*) ;;
  *) echo "qwen4m: unknown command '$1'
usage: qwen4m [pi flags]   start server + open pi
       qwen4m off          stop server" >&2; exit 2 ;;
esac

# Keep pi's extension in step with the repo copy (context window, t/s footer).
ext="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/extensions/multiplex.ts"
mkdir -p "$(dirname "$ext")"
cmp -s "$HERE/agents/pi-extension.ts" "$ext" || cp "$HERE/agents/pi-extension.ts" "$ext"

if served="$(curl -sf -m 2 "$URL")"; then
  case "$served" in
    *"\"$MODEL\""*) ;;
    *) echo "port $PORT already serves something else: $served" >&2; exit 1 ;;
  esac
else
  if pgrep -f "$MATCH" >/dev/null; then
    echo "[a server on :$PORT is still loading]"
  else
    mkdir -p "$(dirname "$LOG")"
    echo "[starting $MODEL on :$PORT, log: $LOG]"
    (cd "$HERE" && nohup .venv/bin/python -m multiplex.server \
        --model "$MODEL" --dflash "$DRAFT" --port "$PORT" --context-length "$CTX" \
        >"$LOG" 2>&1 </dev/null &)
  fi
  for _ in $(seq 180); do
    curl -sf -m 2 "$URL" >/dev/null && break
    if ! pgrep -f "$MATCH" >/dev/null; then
      echo "server exited during startup; last log lines:" >&2
      tail -20 "$LOG" >&2
      exit 1
    fi
    sleep 1
  done
  curl -sf -m 2 "$URL" >/dev/null || { echo "server not ready after 180s, see $LOG" >&2; exit 1; }
  echo "[ready]"
fi

MULTIPLEX_PORTS="$PORT" pi --provider multiplex --model "$MODEL" "$@"
