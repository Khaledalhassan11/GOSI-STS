#!/usr/bin/env bash
# Container entrypoint for a single-service deploy (Render, Fly, docker run).
#
# The host gives us exactly one public port, so both processes live here: the
# realtime backend on loopback, and the demo — which serves the UI and proxies
# /v1/realtime and /api/service through to that backend — on the public port.
set -euo pipefail

cd "$(dirname "$0")"

PORT="${PORT:-7860}"                       # Render injects this.

# On a public address the passcode is what keeps strangers from the recorded
# calls and from spending the keys' credit. Render sets RENDER=true.
if [ -n "${RENDER:-}" ] && [ -z "${APP_PASSCODE:-}" ]; then
  echo "APP_PASSCODE is not set. Add it under Environment in the Render dashboard, then deploy again." >&2
  exit 1
fi

BACKEND_PORT="${REALTIME_PORT:-8765}"
BACKEND_URL="http://127.0.0.1:${BACKEND_PORT}"

# The browser dials this app's own public origin; the demo proxies the last hop
# to BACKEND_URL. RENDER_EXTERNAL_URL is injected by Render (https://x.onrender.com);
# fall back to the hostname, then to localhost for a plain `docker run`.
if [ -z "${SPEECH_TO_SPEECH_URL:-}" ]; then
  if [ -n "${RENDER_EXTERNAL_URL:-}" ]; then
    PUBLIC_WS="wss://${RENDER_EXTERNAL_URL#https://}"
  elif [ -n "${RENDER_EXTERNAL_HOSTNAME:-}" ]; then
    PUBLIC_WS="wss://${RENDER_EXTERNAL_HOSTNAME}"
  else
    PUBLIC_WS="ws://localhost:${PORT}"
  fi
  export SPEECH_TO_SPEECH_URL="${PUBLIC_WS%/}/v1/realtime"
fi
export S2S_UPSTREAM="$BACKEND_URL"

echo "→ realtime backend  $BACKEND_URL/v1/realtime  (loopback)"
echo "→ web UI            0.0.0.0:$PORT"
echo "→ browser dials     $SPEECH_TO_SPEECH_URL"

REALTIME_HOST=127.0.0.1 REALTIME_PORT="$BACKEND_PORT" python -m gosi.server &
BACKEND_PID=$!
WEB_PID=""

stop() {
  trap - EXIT INT TERM
  kill $BACKEND_PID $WEB_PID 2>/dev/null || true
  wait || true
}
trap stop EXIT
trap 'stop; exit 0' INT TERM

# The backend loads the VAD model and the knowledge base before it answers /health.
# Give it room; a slow cold start is not a failure, a dead process is.
echo "waiting for the backend to finish loading…"
for _ in $(seq 1 90); do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "backend exited during startup" >&2
    wait "$BACKEND_PID"
    exit 1
  fi
  if python -c "
import sys, urllib.request
try:
    urllib.request.urlopen('$BACKEND_URL/health', timeout=2)
except Exception:
    sys.exit(1)
" 2>/dev/null; then
    echo "backend ready"
    break
  fi
  sleep 2
done

# The host ends TLS before us and says so in X-Forwarded-Proto; believing it is
# what marks the login cookie as https-only.
FORWARDED_ALLOW_IPS='*' python -m uvicorn --app-dir demo server:app --host 0.0.0.0 --port "$PORT" --ws-per-message-deflate false &
WEB_PID=$!

# Stop the whole container if either process dies, rather than serving a UI
# whose backend is gone (or the reverse). The host then starts a fresh one.
wait -n "$BACKEND_PID" "$WEB_PID" || true
echo "the backend or the web UI has stopped: closing the container" >&2
exit 1
