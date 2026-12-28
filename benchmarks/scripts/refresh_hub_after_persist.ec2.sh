#!/usr/bin/env bash
# After in-flight persist leaves neo4j, rebuild chat-3 hub bridges skipped when
# 3/b2 raised on 28 rel embed failures. Never kills celery or the pack waiter.
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
LOG=/data/brainapi/hub-refresh.log
mkdir -p /data/brainapi

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export PYTHONPATH="$ROOT"
unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN

persist_only() {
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
    if rec.get("status") not in ("submitted", "persisting"):
        continue
    tid = rec.get("task_id")
    bid = rec.get("brain_id") or ""
    if not tid or not tok:
        continue
    req = urllib.request.Request(
        f"http://127.0.0.1:8000/tasks/{tid}",
        headers={"Authorization": f"Bearer {tok}", "X-Brain-ID": bid},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode())
        ingest = body.get("ingest_data") if isinstance(body.get("ingest_data"), dict) else {}
        live = str(
            ingest.get("stage") or body.get("stage") or body.get("status") or body.get("state") or ""
        ).lower()
        if live in {"persisting", "indexing"}:
            inflight.append(f"{rec.get('sample_id')}/{rec.get('unit_id')}:{live}")
    except Exception:
        inflight.append(f"{rec.get('sample_id')}/{rec.get('unit_id')}:err")
print(" ".join(inflight))
PY
}

log "hub-refresh watcher start; celery and pack stay"
while true; do
  live="$(persist_only)"
  log "persist_only=${live:-none}"
  if [ -z "$live" ]; then
    log "no persisting beambeat tasks; rebuild beambeat1m3 hub bridges"
    PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" - <<'PY'
from src.lib.neo4j.client import Neo4jClient
client = Neo4jClient()
n = client.rebuild_hub_bridge_index("beambeat1m3")
print(f"rebuild beambeat1m3 bridges={n}", flush=True)
PY
    log "hub-refresh done"
    exit 0
  fi
  sleep 20
done
