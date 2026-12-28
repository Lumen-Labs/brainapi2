#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
RUN="$BENCH/runs/locomobeat10-eval6"
ANSWERS="$RUN/answers.jsonl"
LOG="$BENCH/runs/locomobeat10/eval6-resume.log"
mkdir -p "$BENCH/runs/locomobeat10"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1
export BENCH_ANSWER_USE_BEDROCK=1
export BENCH_JUDGE_USE_BEDROCK=1
export BENCH_ANSWER_MODEL=us.moonshotai.kimi-k3
export BENCH_JUDGE_MODEL=us.amazon.nova-micro-v1:0

if ! AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 aws sts get-caller-identity >/dev/null 2>&1; then
  log "REFUSE resume: brain-api-root STS expired; run aws login --profile brain-api-root first"
  exit 2
fi

if ! pgrep -f "uvicorn src.services.api.app:app" >/dev/null 2>&1; then
  log "REFUSE resume: API is down; start the existing unbounced API first"
  exit 2
fi

if pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval7" >/dev/null 2>&1; then
  log "REFUSE resume: eval7 is running"
  exit 2
fi

log "Stopping paused eval6 evaluate if present"
pkill -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval6" >/dev/null 2>&1 || true
pkill -f "run_locomo10_eval6.sh" >/dev/null 2>&1 || true
sleep 1

if [ ! -f "$ANSWERS" ]; then
  log "REFUSE resume: missing $ANSWERS"
  exit 2
fi

python3 - "$ANSWERS" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
raw = path.read_text()
kept = []
dropped = 0
for line in raw.splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if row.get("error"):
        dropped += 1
        continue
    kept.append(line)
path.write_text("\n".join(kept) + ("\n" if kept else ""))
print(f"stripped_errors={dropped} kept={len(kept)}")
PY
status=$?
if [ "$status" -ne 0 ]; then
  log "REFUSE resume: failed to strip error rows"
  exit 2
fi

cd "$BENCH" || exit 1
log "LoCoMo eval6 resume n=1540 locomobeat* same unbounced API concurrency=1"
./locomo.sh evaluate --brain-prefix locomobeat --run locomobeat10-eval6 --concurrency 1
log "LOCOMO10 EVAL6 DONE"
./locomo.sh rejudge --run locomobeat10-eval6 --protocol mem0 --concurrency 1
log "LOCOMO10 EVAL6 MEM0 REJUDGE DONE"
