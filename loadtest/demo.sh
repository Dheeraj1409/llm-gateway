#!/usr/bin/env bash
# Two-minute demo: a provider dies under live traffic and the gateway routes around it.
# From llm_gateway/, with Postgres and Redis up, loadtest/key.txt made (README) and nothing
# else on :8000 (Prometheus scrapes it):
#
#   DOCKER_API_VERSION=1.44 docker compose --profile monitoring up -d   # http://127.0.0.1:3000
#   loadtest/demo.sh
#
# Timeline: 0 s  traffic starts, 20 req/s, half streamed, all on stub-a (the primary)
#           30 s stub-a is killed: retries, fallback to stub-b, circuit opens
#           55 s stub-a is back; the circuit's next trial (~60 s) closes it, traffic returns
#           90 s summary: success rate, which model answered, retries
# On the overview dashboard: requests by model, provider errors, models out of rotation.
set -euo pipefail
PORT=${PORT:-8000}
RATE=${RATE:-20}
LOG=${LOG:-${TMPDIR:-/tmp}/gateway-demo.log}
py=.venv/bin/python

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
: > "$LOG"
$py loadtest/stub.py --port 9001 & stub_a=$!
$py loadtest/stub.py --port 9002 &
LOG_JSON=true .venv/bin/uvicorn loadtest.app:app --port "$PORT" --no-access-log >> "$LOG" 2>&1 &
until curl -sf "127.0.0.1:$PORT/health/ready" > /dev/null; do sleep 0.5; done
echo "gateway up on :$PORT, traffic starting"

(sleep 30.5; echo ">>> 30 s: stub-a killed") &
(sleep 55.5; echo ">>> 55 s: stub-a back"; exec $py loadtest/stub.py --port 9001) &
$py loadtest/load.py --port "$PORT" --rate "$RATE" --seconds 90 --kill "$stub_a" --kill-at 30
echo
$py loadtest/summary.py "$LOG"
grep -o '"event": "circuit[a-z_.]*"' "$LOG" | sort | uniq -c
