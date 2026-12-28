#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/beambeat10m/ingest.log"
mkdir -p "$BENCH/runs/beambeat10m"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1

cd "$BENCH" || exit 1
for i in $(seq 1 90); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API ready"
    break
  fi
  sleep 1
done
log "BEAM 10M ingest 10 chats throwaway prefix beambeat pack-batch"
./beam.sh ingest --size 10M --brain-prefix beambeat --run beambeat10mpack --pack-batch --timeout 2400 --concurrency 1
log "BEAM10M INGEST DONE"
