#!/usr/bin/env bash
# Capture frames only (server up, no video compose) — used to debug the capture step in isolation.
set -uo pipefail
REPO=/opt/data/kaggle-aifurgood
PY=$(ls -d /opt/hermes/tools/python-3.14*/bin/python3 2>/dev/null | head -1)
export PYTHONPATH=/opt/data/pylibs:$REPO/src

pkill -f "uvicorn app.server:app" 2>/dev/null || true
sleep 1
cd "$REPO"
"$PY" -m uvicorn app.server:app --host 127.0.0.1 --port 8080 --log-level warning >/tmp/furgood_server.log 2>&1 &
SRV=$!
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/api/health || true)
  [ "$code" = "200" ] && break
  sleep 0.5
done
echo "health: $code"
echo "coach.json served? $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/models/coach.json)"
echo "coach photo served? $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/img/coach_sample.jpg)"
"$PY" "$REPO/tools/capture_frames.py" 2>&1
kill $SRV 2>/dev/null || true
echo "--- server log tail ---"
tail -5 /tmp/furgood_server.log
