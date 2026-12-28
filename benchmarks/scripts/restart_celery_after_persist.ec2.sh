#!/usr/bin/env bash
# After in-flight persist leaves persisting: restart celery onto UNWIND+RLock, resume pack.
# Never kills celery while a beambeat task is persisting (thread pool cannot terminate).
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
BENCH="$ROOT/benchmarks"
LOG=/data/brainapi/celery-handoff.log
INGEST="$BENCH/runs/beambeat1mpack/ingest.jsonl"
mkdir -p /data/brainapi

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export PYTHONPATH="$ROOT"
unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN

persist_inflight() {
  python3.12 - <<'PY'
import json
from pathlib import Path
import urllib.request

env = {}
for line in Path("/opt/brainapi/.env.development").read_text().splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
tok = env.get("BRAINPAT_TOKEN") or env.get("SYSTEM_BRAINPAT_TOKEN")
latest = {}
p = Path("/opt/brainapi/benchmarks/runs/beambeat1mpack/ingest.jsonl")
for line in p.read_text().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    latest[f"{rec.get('sample_id')}|{rec.get('unit_id')}"] = rec
inflight = []
for rec in latest.values():
    if rec.get("status") not in (
        "submitted",
        "persisting",
        "source",
        "consolidating",
        "started",
        "embedding",
        "processing",
        "running",
    ):
        continue
    tid = rec.get("task_id")
    bid = rec.get("brain_id") or "beambeat1m2"
    if not tid or not tok:
        inflight.append(f"{rec.get('sample_id')}/{rec.get('unit_id')}:no-probe")
        continue
    req = urllib.request.Request(
        f"http://127.0.0.1:8000/tasks/{tid}",
        headers={"Authorization": f"Bearer {tok}", "X-Brain-ID": bid},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode())
        status = str(body.get("status") or body.get("state") or "").lower()
        stage = ""
        ingest = body.get("ingest_data")
        if isinstance(ingest, dict):
            stage = str(ingest.get("stage") or "").lower()
        stage = stage or str(body.get("stage") or "").lower()
        live = status or stage
        if live in {
            "persisting",
            "source",
            "consolidating",
            "started",
            "embedding",
            "processing",
            "running",
            "indexing",
        }:
            inflight.append(f"{rec.get('sample_id')}/{rec.get('unit_id')}:{live}")
    except Exception as exc:
        inflight.append(f"{rec.get('sample_id')}/{rec.get('unit_id')}:err")
print(" ".join(inflight))
PY
}

start_celery() {
  if ! grep -q "_flush_rel_batch" "$ROOT/src/lib/neo4j/client.py"; then
    log "REFUSE celery restart: neo4j client missing _flush_rel_batch"
    return 1
  fi
  if ! grep -q "_rel_uuid_type_union" "$ROOT/src/lib/neo4j/client.py"; then
    log "REFUSE celery restart: neo4j client missing _rel_uuid_type_union"
    return 1
  fi
  if ! grep -q "_node_uuid_label_union" "$ROOT/src/lib/neo4j/client.py"; then
    log "REFUSE celery restart: neo4j client missing _node_uuid_label_union"
    return 1
  fi
  if ! grep -F "MATCH (n:{self._node_uuid_label_union()}) WHERE n['uuid'] = \$uuid" "$ROOT/src/lib/neo4j/client.py"; then
    log "REFUSE celery restart: neo4j client missing typed get_by_uuid MATCH"
    return 1
  fi
  if ! grep -q "_milvus_rel_endpoints_match" "$ROOT/src/workers/tasks/ingestion.py"; then
    log "REFUSE celery restart: ingestion missing _milvus_rel_endpoints_match"
    return 1
  fi
  if ! grep -q "uuid_batch_ok" "$ROOT/src/workers/tasks/ingestion.py"; then
    log "REFUSE celery restart: ingestion missing batched get_by_uuids"
    return 1
  fi
  log "Stopping celery worker (persist already terminal)"
  screen -S brainapi-celery -X quit >/dev/null 2>&1 || true
  sleep 2
  pkill -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" || true
  sleep 4
  screen -dmS brainapi-celery bash -lc 'cd /opt/brainapi; export ENV=development AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared CELERY_WORKER_CONCURRENCY=6 PYTHONUNBUFFERED=1 PYTHONPATH=/opt/brainapi AGENT_SCHEMA_ONLY_OUTER_CAP=8; unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; exec /opt/brainapi/.venv/bin/celery -A src.workers.app worker --loglevel=info --pool=threads --concurrency=6'
  for i in $(seq 1 40); do
    if pgrep -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" >/dev/null 2>&1; then
      log "celery worker up pid=$(pgrep -f '/opt/brainapi/.venv/bin/celery -A src.workers.app worker' | head -1)"
      return 0
    fi
    sleep 1
  done
  log "FAIL: celery did not start"
  return 1
}

start_pack() {
  if pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
    log "pack waiter already running; leave it"
    return 0
  fi
  screen -dmS beampack bash -lc 'exec /opt/brainapi/benchmarks/scripts/run_beam1m_ingest.ec2.sh'
  sleep 3
  pgrep -af "python -m beam ingest --size 1M --brain-prefix beambeat" | head -1 | tee -a "$LOG" || log "FAIL: pack waiter did not start"
}

log "handoff watcher start; celery stays until persist is terminal"
while true; do
  live="$(persist_inflight)"
  log "inflight_api=${live:-none}"
  if [ -z "$live" ]; then
    log "no persisting beambeat tasks; restart celery then resume pack"
    start_celery || exit 1
    start_pack
    log "handoff done"
    exit 0
  fi
  sleep 20
done
