#!/usr/bin/env bash
# After a user StopInstances of the R&D host: bring docker/stores/api/celery/pack
# back without re-Architecting completed units. Does not start LME or BEAM 10M.
# Does not bounce uvicorn if the pack waiter is already polling.
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
LOG=/data/brainapi/resume-after-stop.log
mkdir -p /data/brainapi

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

export PYTHONPATH="$ROOT"
unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
SYNC="${BEAM1M_BEAT_SYNC:-s3://brainapi-rnd-bench-515310961483-us-east-1/beat-sync/20261029T1112Z}"

log "resume after user stop"
log "sync beat files from $SYNC"
"$ROOT/.venv/bin/python" - <<PY
import os, sys, boto3
root = os.environ.get("BRAINAPI_ROOT", "/opt/brainapi")
bucket = "brainapi-rnd-bench-515310961483-us-east-1"
prefix = "beat-sync/20261029T1112Z"
pairs = [
    ("retrieve.py", f"{root}/src/services/api/controllers/retrieve.py"),
    ("evaluate.py", f"{root}/benchmarks/beam/evaluate.py"),
    ("sota.py", f"{root}/benchmarks/beam/sota.py"),
    ("answer.py", f"{root}/benchmarks/beam/answer.py"),
    ("bounce_api_retrieve.ec2.sh", f"{root}/benchmarks/scripts/bounce_api_retrieve.ec2.sh"),
    ("restart_celery_after_persist.ec2.sh", f"{root}/benchmarks/scripts/restart_celery_after_persist.ec2.sh"),
    ("run_beam1m_eval.ec2.sh", f"{root}/benchmarks/scripts/run_beam1m_eval.ec2.sh"),
]
s3 = boto3.client("s3", region_name="us-east-1")
for key, dest in pairs:
    s3.download_file(bucket, f"{prefix}/{key}", dest)
    print("synced", key, dest)
PY
sync_rc=$?
if [ "$sync_rc" != 0 ]; then
  log "REFUSE resume: beat-file sync failed"
  exit 2
fi
chmod +x "$ROOT/benchmarks/scripts/bounce_api_retrieve.ec2.sh" "$ROOT/benchmarks/scripts/restart_celery_after_persist.ec2.sh" "$ROOT/benchmarks/scripts/run_beam1m_eval.ec2.sh"
systemctl enable --now docker >/dev/null 2>&1 || true
docker start $(docker ps -aq) >/dev/null 2>&1
systemctl enable --now ollama >/dev/null 2>&1 || true

neo=0
mil=0
for i in $(seq 1 40); do
  neo=0
  mil=0
  curl -sf --max-time 2 http://127.0.0.1:9091/healthz >/dev/null && mil=1
  docker exec brainapi-neo4j cypher-shell -u neo4j -p password 'RETURN 1 AS ok' >/dev/null 2>&1 && neo=1
  log "wait $i neo=$neo mil=$mil"
  if [ "$neo" = 1 ] && [ "$mil" = 1 ]; then
    break
  fi
  sleep 3
done
if [ "$neo" != 1 ] || [ "$mil" != 1 ]; then
  log "REFUSE resume: neo=$neo mil=$mil"
  exit 2
fi

if ! pgrep -f "uvicorn src.services.api.app:app" >/dev/null 2>&1; then
  screen -dmS brainapi-api bash -lc "cd $ROOT; export ENV=development AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared PYTHONUNBUFFERED=1 PYTHONPATH=$ROOT; unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; exec $ROOT/.venv/bin/python -m uvicorn src.services.api.app:app --host 127.0.0.1 --port 8000"
fi
api_ok=0
for i in $(seq 1 40); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null; then
    api_ok=1
    break
  fi
  sleep 2
done
if [ "$api_ok" != 1 ]; then
  log "REFUSE resume: /docs not 200"
  exit 2
fi
log "API_OK"

if ! grep -q "_flush_rel_batch" "$ROOT/src/lib/neo4j/client.py"; then
  log "REFUSE celery: neo4j client missing _flush_rel_batch"
  exit 2
fi
if ! grep -q "uuid_batch_ok" "$ROOT/src/workers/tasks/ingestion.py"; then
  log "REFUSE celery: ingestion missing uuid_batch_ok"
  exit 2
fi

if ! pgrep -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" >/dev/null 2>&1; then
  screen -dmS brainapi-celery bash -lc "cd $ROOT; export ENV=development AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared CELERY_WORKER_CONCURRENCY=6 PYTHONUNBUFFERED=1 PYTHONPATH=$ROOT AGENT_SCHEMA_ONLY_OUTER_CAP=8; unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; exec $ROOT/.venv/bin/celery -A src.workers.app worker --loglevel=info --pool=threads --concurrency=6"
fi
celery_ok=0
for i in $(seq 1 20); do
  if pgrep -f "/opt/brainapi/.venv/bin/celery -A src.workers.app worker" >/dev/null; then
    celery_ok=1
    break
  fi
  sleep 1
done
if [ "$celery_ok" != 1 ]; then
  log "REFUSE resume: celery did not start"
  exit 2
fi
log "CELERY_OK pid=$(pgrep -f '/opt/brainapi/.venv/bin/celery -A src.workers.app worker' | head -1)"

if ! pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  screen -dmS beampack bash -lc "exec $ROOT/benchmarks/scripts/run_beam1m_ingest.ec2.sh"
  sleep 4
fi
if ! pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  log "FAIL: pack waiter did not start"
  exit 1
fi
log "PACK_OK pid=$(pgrep -f 'python -m beam ingest --size 1M --brain-prefix beambeat' | head -1)"
curl -sS -m 5 -o /dev/null -w "docs %{http_code}\n" http://127.0.0.1:8000/docs | tee -a "$LOG"
log "resume done"
exit 0
