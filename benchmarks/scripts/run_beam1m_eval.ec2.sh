#!/usr/bin/env bash
# EC2-only 700Q product eval. Refuses unless pack is complete. Bounces retrieve first.
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/beambeat1meval/eval.log"
mkdir -p "$BENCH/runs/beambeat1meval"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_REGION=us-east-1
export AWS_DEFAULT_REGION=us-east-1
unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export BENCH_ANSWER_USE_BEDROCK=1
export BENCH_JUDGE_USE_BEDROCK=1
export BENCH_ANSWER_MODEL=us.moonshotai.kimi-k3
export BENCH_JUDGE_MODEL=us.amazon.nova-micro-v1:0

cd "$BENCH" || exit 1
if pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  log "REFUSE eval: BEAM 1M pack still running"
  exit 2
fi
pack_ready="$(python3.12 - <<'PY'
import json
from collections import Counter
from pathlib import Path
p = Path("/opt/brainapi/benchmarks/runs/beambeat1mpack/ingest.jsonl")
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
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null; then
    log "API ready"
    break
  fi
  sleep 1
done
log "Bounce retrieve stack before 700Q evaluate"
bash "$BENCH/scripts/bounce_api_retrieve.ec2.sh" "$LOG" || exit 2
log "BEAM 1M evaluate 35 chats 700Q prefix beambeat run beambeat1meval"
./beam.sh evaluate --size 1M --brain-prefix beambeat --run beambeat1meval --concurrency 1
log "BEAM 1M EVAL DONE"
