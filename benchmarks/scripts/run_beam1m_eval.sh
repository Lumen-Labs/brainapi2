#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/beambeat1meval/eval.log"
mkdir -p "$BENCH/runs/beambeat1meval"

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
if pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  log "REFUSE eval: BEAM 1M pack still running"
  exit 2
fi
pack_ready="$(python3 - <<'PY'
import json
from collections import Counter
from pathlib import Path
p = Path("/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
if p.exists():
    for line in p.open():
        if line.strip():
            row = json.loads(line)
            latest[(row.get("sample_id"), row.get("unit_id"))] = row
done = [r for r in latest.values() if r.get("status") in ("completed", "partial_failed")]
by_chat = Counter(r.get("sample_id") for r in done)
full = sum(1 for n in by_chat.values() if n >= 10)
print(1 if len(done) >= 350 and full >= 35 else 0)
PY
)"
if [ "${pack_ready}" != "1" ]; then
  log "REFUSE eval: beambeat1mpack incomplete (need 35 chats x 10 packed batches)"
  exit 2
fi
for i in $(seq 1 90); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API ready"
    break
  fi
  sleep 1
done
log "Bounce retrieve stack before 700Q evaluate"
bash "$BENCH/scripts/bounce_api_retrieve.sh" "$LOG"
log "BEAM 1M evaluate 35 chats 700Q prefix beambeat run beambeat1meval"
./beam.sh evaluate --size 1M --brain-prefix beambeat --run beambeat1meval --concurrency 1
log "BEAM 1M EVAL DONE"
