#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/locomobeat10/eval5.log"
mkdir -p "$BENCH/runs/locomobeat10"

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
log "LoCoMo full-10 evaluate n=1540 locomobeat* run locomobeat10-eval5 concurrency=1"
./locomo.sh evaluate --brain-prefix locomobeat --run locomobeat10-eval5 --concurrency 1
log "LOCOMO10 EVAL5 DONE"

log "Resume BEAM 1M pack-batch"
./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 2400 --concurrency 1
PACK_INGEST="$BENCH/runs/beambeat1mpack/ingest.jsonl"
if [ ! -s "$PACK_INGEST" ]; then
  log "BEAM PACK MISSING ingest.jsonl; guard will retry"
  exit 1
fi
log "BEAM PACK RESUME DONE $(wc -l < "$PACK_INGEST" | tr -d ' ') ingest rows"
