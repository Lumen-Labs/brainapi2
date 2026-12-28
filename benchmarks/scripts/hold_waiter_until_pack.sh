#!/usr/bin/env bash
set -euo pipefail
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
LOG="$ROOT/benchmarks/runs/locomobeat10/waiter-hold.log"
INGEST="$ROOT/benchmarks/runs/beambeat1mpack/ingest.jsonl"
MIN_COMPLETED="${MIN_COMPLETED:-35}"
WAITER_PID="${1:-12738}"
REJUDGE_PID="${2:-70961}"
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

completed_count() {
  python3 - <<'PY'
import json
from pathlib import Path
path = Path("/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
if path.exists():
    for line in path.open():
        if line.strip():
            row = json.loads(line)
            latest[(row.get("sample_id"), row.get("unit_id"))] = row
print(sum(1 for row in latest.values() if row.get("status") == "completed"))
PY
}

log "waiting for rejudge pid $REJUDGE_PID to exit before holding waiter $WAITER_PID"
while kill -0 "$REJUDGE_PID" 2>/dev/null; do
  sleep 20
done
log "rejudge gone; SIGSTOP waiter $WAITER_PID until pack completed>=$MIN_COMPLETED"
kill -STOP "$WAITER_PID" 2>/dev/null || true

while true; do
  done_n="$(completed_count)"
  log "completed pack units=$done_n"
  if [ "$done_n" -ge "$MIN_COMPLETED" ]; then
    break
  fi
  sleep 20
done

log "pack complete enough; SIGCONT waiter $WAITER_PID"
kill -CONT "$WAITER_PID" 2>/dev/null || true
log "waiter continued"
