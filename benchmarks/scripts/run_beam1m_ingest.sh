#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/beambeat1mpack/ingest.log"
mkdir -p "$BENCH/runs/beambeat1mpack"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1

cd "$ROOT" || exit 1
if ! pgrep -f '/.venv/bin/celery -A src.workers.app worker' >/dev/null 2>&1; then
  log "Starting celery worker"
  screen -dmS brainapi-celery bash -lc 'export AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 ENV=development MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared CELERY_WORKER_CONCURRENCY=10; cd /Users/christiannonis/Documents/Projects/brainapi2; exec ./.venv/bin/celery -A src.workers.app worker --loglevel=info --pool=threads --concurrency=10'
  sleep 3
fi
cd "$BENCH" || exit 1
for i in $(seq 1 90); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API ready"
    break
  fi
  sleep 1
done
log "BEAM 1M pack-batch ingest throwaway prefix beambeat (35 chats, resume beambeat1mpack)"
./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 7200 --concurrency 2 2>&1 | tee -a "$LOG"
log "BEAM1M INGEST DONE"
