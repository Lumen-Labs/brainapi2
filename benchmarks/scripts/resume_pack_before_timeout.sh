#!/usr/bin/env bash
set -euo pipefail
ROOT=/Users/christiannonis/Documents/Projects/brainapi2
BENCH="$ROOT/benchmarks"
INGEST="$BENCH/runs/beambeat1mpack/ingest.jsonl"
LOG="$BENCH/runs/locomobeat10/pack-timeout-resume.log"
MARGIN="${MARGIN:-180}"
PACK_TIMEOUT="${PACK_TIMEOUT:-7200}"
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

in_flight() {
  /usr/bin/python3 - <<'PY'
import json
from pathlib import Path
p = Path("/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
if p.exists():
    for line in p.open():
        if line.strip():
            row = json.loads(line)
            latest[(row.get("sample_id"), row.get("unit_id"))] = row
submitted = None
completed = 0
for (sid, uid), row in latest.items():
    status = row.get("status") or "missing"
    if status == "completed":
        completed += 1
    if status == "submitted":
        submitted = f"{sid}/{uid}"
print(submitted or "none", completed)
PY
}

etime_s() {
  local pid="$1"
  /usr/bin/python3 - "$pid" <<'PY'
import subprocess, sys
pid = sys.argv[1]
try:
    raw = subprocess.check_output(["ps", "-p", pid, "-o", "etime="], text=True).strip()
except subprocess.CalledProcessError:
    raw = ""
if not raw:
    print("")
    raise SystemExit(0)
days = 0
if "-" in raw:
    d, raw = raw.split("-", 1)
    days = int(d)
parts = [int(x) for x in raw.split(":")]
if len(parts) == 3:
    h, m, s = parts
elif len(parts) == 2:
    h, m, s = 0, parts[0], parts[1]
else:
    h, m, s = 0, 0, parts[0]
print(days * 86400 + h * 3600 + m * 60 + s)
PY
}

pack_pid() {
  pgrep -n -f 'python -m beam ingest --size 1M --brain-prefix beambeat' || true
}

start_pack_resume() {
  screen -S beampackretry -X quit >/dev/null 2>&1 || true
  sleep 1
  screen -dmS beampackretry bash -lc 'export BENCH_PROFILE=product AWS_PROFILE=brain-api-root AWS_REGION=us-east-1 PYTHONUNBUFFERED=1; cd /Users/christiannonis/Documents/Projects/brainapi2/benchmarks; exec ./beam.sh ingest --size 1M --brain-prefix beambeat --run beambeat1mpack --pack-batch --timeout 7200 --concurrency 1'
  sleep 2
  pgrep -fl 'beam ingest --size 1M --brain-prefix beambeat' || true
}

log "watch pack client; resume wait if timeout is within ${MARGIN}s while a unit is submitted"
missing=0
while true; do
  pid="$(pack_pid || true)"
  read -r flight completed <<<"$(in_flight)"
  if [ -z "${pid:-}" ]; then
    missing=$((missing + 1))
    if [ "$missing" -ge 5 ]; then
      log "pack client missing ${missing}x flight=$flight completed=$completed; watcher exit"
      exit 0
    fi
    log "pack client missing and flight=$flight completed=$completed; resume wait"
    start_pack_resume
    sleep 20
    continue
  fi
  missing=0
  elapsed="$(etime_s "$pid" || true)"
  if [ -z "${elapsed:-}" ]; then
    sleep 15
    continue
  fi
  left=$((PACK_TIMEOUT - elapsed))
  log "pack_pid=$pid elapsed_s=$elapsed timeout_left_s=$left flight=$flight completed=$completed"
  if [ "$left" -le "$MARGIN" ]; then
    log "timeout near; kill pack client only and resume wait on live task"
    kill "$pid" 2>/dev/null || true
    sleep 2
    start_pack_resume
    sleep 20
    continue
  fi
  sleep 20
done
