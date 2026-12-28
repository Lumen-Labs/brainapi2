#!/usr/bin/env bash
set +e
LOCOMO_INGEST_PID="${LOCOMO_INGEST_PID:-80320}"
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/locomobeat10/waiter.log"
mkdir -p "$BENCH/runs/locomobeat10"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1

log "Waiting for LoCoMo-10 ingest pid $LOCOMO_INGEST_PID"
while kill -0 "$LOCOMO_INGEST_PID" 2>/dev/null; do
  sleep 30
done
log "LoCoMo-10 ingest process exited"

cd "$BENCH" || exit 1
log "Retry locomo ingest (failed sessions, skip completed)"
./locomo.sh ingest --brain-prefix locomobeat --run locomobeat10 --timeout 1800 --concurrency 4
log "Second retry locomo ingest"
./locomo.sh ingest --brain-prefix locomobeat --run locomobeat10 --timeout 1800 --concurrency 4

log "Bouncing API for 7k reader-token cap"
pkill -f "uvicorn src.services.api.app:app" >/dev/null 2>&1
sleep 3
export ENV=development
export MONGO_PASSWORD=example
export NEO4J_PASSWORD=password
export MONGO_SYSTEM_DATABASE=brainapi_system
export NEO4J_SINGLE_DATABASE=neo4j
export MILVUS_SINGLE_DATABASE=brainapi_shared
cd "$ROOT" || exit 1
nohup poetry run python -m uvicorn src.services.api.app:app --host 0.0.0.0 --port 8000 \
  >> "$BENCH/runs/locomobeat10/api-bounce.log" 2>&1 &
for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API up with token-cap retrieve"
    break
  fi
  sleep 1
done

cd "$BENCH" || exit 1
log "LoCoMo full-10 evaluate n=1540 locomobeat* run locomobeat10-eval2"
./locomo.sh evaluate --brain-prefix locomobeat --run locomobeat10-eval2 --concurrency 2
log "LOCOMO10 EVAL DONE"

log "Resume BEAM 1M pack-batch"
./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 2400 --concurrency 2
log "BEAM PACK RESUME DONE"
