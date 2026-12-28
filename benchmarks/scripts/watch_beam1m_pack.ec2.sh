#!/usr/bin/env bash
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
LOG=/data/brainapi/watch.log
INGEST="$ROOT/benchmarks/runs/beambeat1mpack/ingest.jsonl"
mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }
while true; do
  if ! pgrep -f 'python -m beam ingest --size 1M --brain-prefix beambeat' >/dev/null 2>&1; then
    log "pack process idle"
  fi
  n2=$(docker exec brainapi-neo4j cypher-shell -u neo4j -p password --format plain "MATCH (n) WHERE n.brain_id = 'beambeat1m2' RETURN count(n) AS n2" 2>/dev/null | tail -n 1 | tr -d '[:space:]')
  hb2=$(docker exec brainapi-neo4j cypher-shell -u neo4j -p password --format plain "MATCH (a)-[r:HUB_BRIDGE]->(b) WHERE a.brain_id = 'beambeat1m2' RETURN count(r) AS hb2" 2>/dev/null | tail -n 1 | tr -d '[:space:]')
  python3.12 - "$INGEST" "$n2" "$hb2" <<'PY' | tee -a "$LOG"
import json, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
p = Path(sys.argv[1])
n2 = sys.argv[2]
hb2 = sys.argv[3]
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
        f"chats_with_10={done_chats}/35 in_flight={submitted} n2={n2} hb2={hb2}"
)
PY
  sleep 120
done
