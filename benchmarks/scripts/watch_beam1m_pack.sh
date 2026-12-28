#!/usr/bin/env bash
set +e
LOG=/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/progress.log
INGEST=/Users/christiannonis/Documents/Projects/brainapi2/benchmarks/runs/beambeat1mpack/ingest.jsonl
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
while true; do
  if ! pgrep -f 'beam ingest --size 1M --brain-prefix beambeat' >/dev/null 2>&1; then
    log "pack process idle"
  fi
  /usr/bin/python3 - "$INGEST" <<'PY' | tee -a "$LOG"
import json, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
p = Path(sys.argv[1])
latest = {}
if p.exists():
    for line in p.open():
        if line.strip():
            row = json.loads(line)
            latest[(row.get("sample_id"), row.get("unit_id"))] = row
st = Counter(r.get("status") for r in latest.values())
chats = Counter()
for (sid, _), r in latest.items():
    if r.get("status") in ("completed", "partial_failed"):
        chats[sid] += 1
submitted = [
    f"{r.get('sample_id')}/{r.get('unit_id')}"
    for r in latest.values()
    if r.get("status") == "submitted"
]
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
done_chats = sum(1 for n in chats.values() if n >= 10)
print(
    f"{now} unique={len(latest)} completed={st.get('completed', 0)} "
    f"submitted={st.get('submitted', 0)} failed={st.get('failed', 0)} "
    f"chats_with_10={done_chats}/35 in_flight={submitted}"
)
PY
  sleep 120
done
