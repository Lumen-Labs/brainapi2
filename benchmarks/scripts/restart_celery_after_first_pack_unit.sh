#!/usr/bin/env bash
set -euo pipefail
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
INGEST="$BENCH/runs/beambeat1mpack/ingest.jsonl"
LOG="$BENCH/runs/locomobeat10/celery-after-b1.log"
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1

latest_status() {
  python3 - <<'PY'
import json
from pathlib import Path
p = Path("/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
if p.exists():
    for line in p.open():
        if line.strip():
            row = json.loads(line)
            latest[(row.get("sample_id"), row.get("unit_id"))] = row
b1 = latest.get(("1M/1", "b1"), {})
b2 = latest.get(("1M/1", "b2"), {})
print(b1.get("status") or "missing", b2.get("status") or "missing", (b2.get("task_id") or "")[:13])
PY
}

start_celery() {
  screen -S brainapi-celery -X quit >/dev/null 2>&1 || true
  sleep 1
  pkill -f '/.venv/bin/celery -A src.workers.app worker' || true
  sleep 3
  screen -dmS brainapi-celery bash -lc 'export AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 ENV=development MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared CELERY_WORKER_CONCURRENCY=10; cd /Users/christiannonis/Documents/Projects/brainapi2; exec ./.venv/bin/celery -A src.workers.app worker --loglevel=info --pool=threads --concurrency=10'
  for i in $(seq 1 30); do
    if pgrep -f '/.venv/bin/celery -A src.workers.app worker' >/dev/null 2>&1; then
      log "celery worker up"
      return 0
    fi
    sleep 1
  done
  log "FAIL: celery did not start"
  return 1
}

start_pack_resume() {
  pkill -f 'beam ingest --size 1M --brain-prefix beambeat' || true
  screen -S beampackretry -X quit >/dev/null 2>&1 || true
  sleep 1
  screen -dmS beampackretry bash -lc 'export BENCH_PROFILE=product AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 PYTHONUNBUFFERED=1; cd /Users/christiannonis/Documents/Projects/brainapi2/benchmarks; exec ./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 7200 --concurrency 1'
  sleep 2
  pgrep -fl 'beam ingest --size 1M --brain-prefix beambeat' || true
}

log "watch 1M/1 b1 until completed, then restart celery before b2"
while true; do
  read -r b1_status b2_status b2_task <<<"$(latest_status)"
  log "b1=$b1_status b2=$b2_status task=${b2_task:-none}"
  if [ "$b1_status" = "completed" ] && [ "$b2_status" != "submitted" ] && [ "$b2_status" != "completed" ]; then
    log "b1 completed and b2 not in flight; restart celery then resume pack"
    pkill -f 'beam ingest --size 1M --brain-prefix beambeat' || true
    sleep 1
    start_celery
    start_pack_resume
    log "handed off to resumed pack on new celery"
    exit 0
  fi
  if [ "$b1_status" = "completed" ] && [ "$b2_status" = "submitted" ]; then
    log "b2 already submitted on current celery; leave worker alone"
    exit 0
  fi
  sleep 8
done
