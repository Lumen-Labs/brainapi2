#!/usr/bin/env bash
# EC2 pack resume. Instance role, loopback API. Does not bounce celery/uvicorn.
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/beambeat1mpack/ingest.log"
PIDFILE=/data/brainapi/pack.pid
mkdir -p "$BENCH/runs/beambeat1mpack" /data/brainapi

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_REGION=us-east-1
export AWS_DEFAULT_REGION=us-east-1
unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"

if pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  log "REFUSE ingest start: pack waiter already running"
  exit 2
fi
if ! pgrep -f "celery -A src.workers.app worker" >/dev/null 2>&1; then
  log "REFUSE ingest start: celery worker not running"
  exit 2
fi
cd "$BENCH" || exit 1
echo $$ > "$PIDFILE"
log "BEAM 1M pack-batch resume prefix beambeat (concurrency=2, interleaved brains)"
./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 7200 --concurrency 2 2>&1 | tee -a "$LOG"
log "BEAM1M INGEST DONE"
