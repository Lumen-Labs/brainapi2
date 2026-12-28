#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/beambeat10meval/eval.log"
mkdir -p "$BENCH/runs/beambeat10meval"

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
log "BEAM 10M evaluate 10 chats 200Q prefix beambeat run beambeat10meval"
./beam.sh evaluate --size 10M --brain-prefix beambeat --run beambeat10meval --concurrency 1
log "BEAM 10M EVAL DONE"
