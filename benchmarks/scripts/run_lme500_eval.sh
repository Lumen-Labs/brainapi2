#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/lmebeat500/eval.log"
mkdir -p "$BENCH/runs/lmebeat500"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1
export BENCH_ANSWER_USE_BEDROCK=1
export BENCH_JUDGE_USE_BEDROCK=1
export BENCH_ANSWER_MODEL=us.moonshotai.kimi-k3
export BENCH_JUDGE_MODEL=us.amazon.nova-micro-v1:0

cd "$BENCH" || exit 1
for i in $(seq 1 90); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API ready"
    break
  fi
  sleep 1
done
log "LME-500 evaluate prefix lmebeat run lmebeat500eval"
./longmemeval.sh evaluate --brain-prefix lmebeat --run lmebeat500eval --concurrency 1
log "LME500 EVAL DONE"
