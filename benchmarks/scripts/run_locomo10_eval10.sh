#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/locomobeat10/eval10.log"
mkdir -p "$BENCH/runs/locomobeat10"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval9" >/dev/null 2>&1; then
  log "REFUSE eval10: locomobeat10-eval9 still running"
  exit 2
fi
if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval10" >/dev/null 2>&1; then
  log "REFUSE eval10: locomobeat10-eval10 already running"
  exit 2
fi

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1
export BENCH_ANSWER_USE_BEDROCK=1
export BENCH_JUDGE_USE_BEDROCK=1
export BENCH_ANSWER_MODEL=us.moonshotai.kimi-k3
export BENCH_JUDGE_MODEL=us.amazon.nova-micro-v1:0

cd "$ROOT" || exit 1
log "Bouncing API onto eval10 retrieve stack"
"$BENCH/scripts/bounce_api_retrieve.sh" "$BENCH/runs/locomobeat10/bounce-eval10.log"
bounce_rc=$?
if [ "$bounce_rc" -ne 0 ]; then
  log "REFUSE eval10: bounce failed rc=$bounce_rc"
  exit "$bounce_rc"
fi

cd "$BENCH" || exit 1
log "LoCoMo full-10 evaluate n=1540 locomobeat* run locomobeat10-eval10 concurrency=1"
./locomo.sh evaluate --brain-prefix locomobeat --run locomobeat10-eval10 --concurrency 1
log "LOCOMO10 EVAL10 DONE"
./locomo.sh rejudge --run locomobeat10-eval10 --protocol mem0 --concurrency 1
log "LOCOMO10 EVAL10 MEM0 REJUDGE DONE"
