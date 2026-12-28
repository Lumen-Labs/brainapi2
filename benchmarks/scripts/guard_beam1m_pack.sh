#!/usr/bin/env bash
set -euo pipefail
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/locomobeat10/pack-guard.log"
INGEST="$BENCH/runs/beambeat1mpack/ingest.jsonl"
MIN_COMPLETED="${MIN_COMPLETED:-35}"
mkdir -p "$BENCH/runs/locomobeat10"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1

WAIT_PID="${1:-}"
completed_count() {
  python3 - <<'PY'
import json
from pathlib import Path
path = Path("/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
if path.exists():
    for line in path.open():
        if line.strip():
            row = json.loads(line)
            latest[(row.get("sample_id"), row.get("unit_id"))] = row
print(sum(1 for row in latest.values() if row.get("status") == "completed"))
PY
}

if [ -n "$WAIT_PID" ]; then
  log "waiting for pack/evaluate pid $WAIT_PID to exit"
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
  log "pid $WAIT_PID gone"
fi

while pgrep -f "beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; do
  log "beam 1M pack still running; wait"
  sleep 20
done

done_n="$(completed_count)"
log "completed pack units=$done_n min=$MIN_COMPLETED"
if [ "$done_n" -ge "$MIN_COMPLETED" ]; then
  log "pack ingest complete enough"
  exit 0
fi

log "pack incomplete; restart celery so hung ingest_data threads do not block retry"
pkill -f '/.venv/bin/celery -A src.workers.app worker' || true
sleep 3
screen -dmS brainapi-celery bash -lc 'export AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 ENV=development MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared CELERY_WORKER_CONCURRENCY=10; cd /Users/christiannonis/Documents/Projects/brainapi2; exec ./.venv/bin/celery -A src.workers.app worker --loglevel=info --pool=threads --concurrency=10'
for i in $(seq 1 30); do
  if pgrep -f '/.venv/bin/celery -A src.workers.app worker' >/dev/null 2>&1; then
    log "celery worker up"
    break
  fi
  sleep 1
done
log "running BEAM 1M pack-batch concurrency=1 --no-resume (dead submitted task_ids must not be waited)"
cd "$BENCH"
./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 2400 --concurrency 1 --no-resume
done_n="$(completed_count)"
log "after retry completed pack units=$done_n"
if [ "$done_n" -lt "$MIN_COMPLETED" ]; then
  log "FAIL: pack still below $MIN_COMPLETED completed units"
  exit 1
fi
log "pack recovered"
