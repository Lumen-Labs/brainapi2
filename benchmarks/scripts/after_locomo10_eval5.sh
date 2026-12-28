#!/usr/bin/env bash
set +e
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
LOG="$BENCH/runs/locomobeat10/eval5-rejudge.log"
mkdir -p "$BENCH/runs/locomobeat10"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export BENCH_PROFILE=product
export AWS_PROFILE=brain-api-root
export AWS_REGION=us-east-1
export PYTHONUNBUFFERED=1

cd "$BENCH" || exit 1
log "Waiting for locomobeat10-eval5 python to exit"
while pgrep -f "locomo evaluate --brain-prefix locomobeat --run locomobeat10-eval5" >/dev/null 2>&1; do
  sleep 30
done
log "eval5 python gone; protocol rejudge mem0"
./locomo.sh rejudge --run locomobeat10-eval5 --protocol mem0 --concurrency 1
log "REJUDGE DONE"

log "Wait for BEAM 1M pack from eval5 parent (if it started)"
sleep 15
pack_completed() {
  python3 - <<'PY'
import json
from pathlib import Path
path = Path("/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
if path.exists():
    for line in path.open():
        if line.strip():
            row = json.loads(line)
            sid, uid = row.get("sample_id"), row.get("unit_id")
            if sid and uid:
                latest[(sid, uid)] = row
print(sum(1 for row in latest.values() if row.get("status") == "completed"))
PY
}
while true; do
  while pgrep -f "beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; do
    sleep 30
  done
  done_n="$(pack_completed)"
  log "BEAM 1M pack process idle; completed=$done_n"
  if [ "${done_n:-0}" -ge 35 ]; then
    break
  fi
  log "Pack exited before 35 completed units; not starting LME yet"
  sleep 60
done
log "BEAM 1M pack idle; LME-500 ingest"
bash "$BENCH/scripts/run_lme500_ingest.sh"
log "LME-500 ingest returned; BEAM 10M 10 chats"
bash "$BENCH/scripts/run_beam10m_ingest.sh"
log "Ingests idle; bounce API so retrieve fixes load"
bash "$BENCH/scripts/bounce_api_retrieve.sh" "$LOG"
log "LoCoMo eval6 on locomobeat* after bounce"
bash "$BENCH/scripts/run_locomo10_eval6.sh"
log "BEAM 1M 700Q evaluate"
bash "$BENCH/scripts/run_beam1m_eval.sh"
log "LME-500 evaluate"
bash "$BENCH/scripts/run_lme500_eval.sh"
log "BEAM 10M 200Q evaluate"
bash "$BENCH/scripts/run_beam10m_eval.sh"
log "POST-EVAL5 SUITE PIPELINE DONE"
