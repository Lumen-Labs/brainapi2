#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
LOG="${1:-$ROOT/benchmarks/runs/locomobeat10/bounce-api.log}"
mkdir -p "$(dirname "$LOG")"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval5" >/dev/null 2>&1; then
  log "REFUSE bounce: locomobeat10-eval5 still running"
  exit 2
fi
if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval6" >/dev/null 2>&1; then
  log "REFUSE bounce: locomobeat10-eval6 still running"
  exit 2
fi
if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval7" >/dev/null 2>&1; then
  log "REFUSE bounce: locomobeat10-eval7 still running"
  exit 2
fi
if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval8" >/dev/null 2>&1; then
  log "REFUSE bounce: locomobeat10-eval8 still running"
  exit 2
fi
if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval9" >/dev/null 2>&1; then
  log "REFUSE bounce: locomobeat10-eval9 still running"
  exit 2
fi
if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval10" >/dev/null 2>&1; then
  log "REFUSE bounce: locomobeat10-eval10 still running"
  exit 2
fi
if pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  log "REFUSE bounce: BEAM 1M pack still polling /tasks"
  exit 2
fi
if pgrep -f "python -m beam ingest --size 10M" >/dev/null 2>&1; then
  log "REFUSE bounce: BEAM 10M ingest still polling /tasks"
  exit 2
fi
if pgrep -f "longmemeval ingest --brain-prefix lmebeat" >/dev/null 2>&1; then
  log "REFUSE bounce: LME-500 ingest still polling /tasks"
  exit 2
fi

log "Stopping uvicorn for retrieve reload; celery stays"
pkill -f "uvicorn src.services.api.app:app" || true
sleep 3
screen -S brainapi-api -X quit >/dev/null 2>&1 || true
sleep 1
screen -dmS brainapi-api bash -lc 'export AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 ENV=development MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared; cd /Users/christiannonis/Documents/Projects/brainapi2; exec ./.venv/bin/python -m uvicorn src.services.api.app:app --host 0.0.0.0 --port 8000'
for i in $(seq 1 60); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API bounced and /docs=200"
    exit 0
  fi
  sleep 1
done
log "API bounce failed: /docs not 200"
exit 1
