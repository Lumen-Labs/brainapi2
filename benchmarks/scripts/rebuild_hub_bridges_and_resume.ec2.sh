#!/usr/bin/env bash
# Rel persist for chat-2 b5/b6 is done (nodes plateaued; only HUB_BRIDGE MERGEs remain).
# Full User clique is C(978,2)≈478k serial MERGEs (~hours). Product retrieve uses
# max_per_hub=3, so the clique is ingest-time waste. Cap membership, UNWIND-rebuild,
# mark those tasks completed without re-Architect, resume pack.
set -euo pipefail
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
LOG=/data/brainapi/hub-rebuild.log
mkdir -p /data/brainapi
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export ENV=development
export AWS_REGION=us-east-1
export AWS_DEFAULT_REGION=us-east-1
unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT"
export MONGO_PASSWORD=example
export NEO4J_PASSWORD=password
export MONGO_SYSTEM_DATABASE=brainapi_system
export NEO4J_SINGLE_DATABASE=neo4j
export MILVUS_SINGLE_DATABASE=brainapi_shared

log "stop handoff watcher"
pkill -f restart_celery_after_persist.ec2 || true
screen -S beamhandoff -X quit >/dev/null 2>&1 || true
pkill -f "python -m beam ingest --size 1M --brain-prefix beambeat" || true
pkill -9 -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" || true
screen -S brainapi-celery -X quit >/dev/null 2>&1 || true
sleep 2
log "create EVENT uuid index so UNWIND MATCH can seek"
docker exec brainapi-neo4j cypher-shell -u neo4j -p password \
  "CREATE RANGE INDEX event_uuid IF NOT EXISTS FOR (n:EVENT) ON (n.uuid);" || true
for i in $(seq 1 60); do
  state=$(docker exec brainapi-neo4j cypher-shell -u neo4j -p password --format plain \
    "SHOW INDEXES YIELD name, state WHERE name = 'event_uuid' RETURN state;" | tail -n 1 | tr -d '[:space:]')
  log "index_state=$state"
  if [ "$state" = "ONLINE" ]; then
    break
  fi
  sleep 2
done

log "UNWIND rebuild hub bridges with EVENT-uuid MATCH + stratified cap"
"$ROOT/.venv/bin/python" - <<'PY' | tee -a "$LOG"
import json
from datetime import datetime, timezone
from pathlib import Path

from src.lib.neo4j.client import Neo4jClient
from src.workers.tasks.ingestion import set_ingestion_task_status

client = Neo4jClient()
for brain_id in ("beambeat1m1", "beambeat1m2"):
    n = client.rebuild_hub_bridge_index(brain_id)
    print(f"rebuild {brain_id} bridges={n}", flush=True)

ingest = Path("/opt/brainapi/benchmarks/runs/beambeat1mpack/ingest.jsonl")
latest = {}
for line in ingest.read_text().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    latest[(rec.get("sample_id"), rec.get("unit_id"))] = rec
now = datetime.now(timezone.utc).isoformat()
for key in (("1M/2", "b5"), ("1M/2", "b6")):
    rec = dict(latest[key])
    tid = rec["task_id"]
    brain = rec.get("brain_id") or "beambeat1m2"
    set_ingestion_task_status(tid, brain, "completed", stage="persisting")
    rec["status"] = "completed"
    rec["timestamp"] = now
    rec["error"] = None
    ingest.write_text(ingest.read_text() + json.dumps(rec) + "\n")
    print(f"marked {key[0]}/{key[1]} {tid} completed", flush=True)
print("done", flush=True)
PY

log "start celery onto UNWIND+lock+cap"
screen -dmS brainapi-celery bash -lc 'cd /opt/brainapi; export ENV=development AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared CELERY_WORKER_CONCURRENCY=6 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/brainapi; unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; exec /opt/brainapi/.venv/bin/celery -A src.workers.app worker --loglevel=info --pool=threads --concurrency=6'
for i in $(seq 1 40); do
  if pgrep -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" >/dev/null 2>&1; then
    log "celery up"
    break
  fi
  sleep 1
done
if ! pgrep -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" >/dev/null 2>&1; then
  log "FAIL: celery did not start"
  exit 1
fi
chmod +x "$ROOT/benchmarks/scripts/run_beam1m_ingest.ec2.sh"
log "resume pack interleaved"
screen -dmS beampack bash -lc 'exec /opt/brainapi/benchmarks/scripts/run_beam1m_ingest.ec2.sh'
sleep 4
pgrep -af "python -m beam ingest --size 1M --brain-prefix beambeat" | head -1 | tee -a "$LOG" || {
  log "FAIL: pack waiter did not start"
  exit 1
}
docker exec brainapi-neo4j cypher-shell -u neo4j -p password --format plain \
  "MATCH (a)-[r:HUB_BRIDGE]->(b) WHERE a.brain_id = 'beambeat1m2' RETURN count(r) AS hb2;" | tee -a "$LOG"
log "rebuild+resume done"
