#!/usr/bin/env bash
# EC2-only: bounce loopback uvicorn so disk retrieve.py loads. Never 0.0.0.0.
set +e
ROOT="${BRAINAPI_ROOT:-/opt/brainapi}"
LOG="${1:-/data/brainapi/bounce-api.log}"
mkdir -p "$(dirname "$LOG")"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

if pgrep -f "python -m beam ingest --size 1M --brain-prefix beambeat" >/dev/null 2>&1; then
  log "REFUSE bounce: BEAM 1M pack still polling /tasks"
  exit 2
fi
if pgrep -f "python -m beam ingest --size 10M" >/dev/null 2>&1; then
  log "REFUSE bounce: BEAM 10M ingest still polling /tasks"
  exit 2
fi
if pgrep -f "longmemeval ingest --brain-prefix lmebeat" >/dev/null 2>&1; then
  log "REFUSE bounce: LME-500 ingest still polling /tasks"
  exit 2
fi

RETRIEVE="$ROOT/src/services/api/controllers/retrieve.py"
if ! grep -q "_explode_hits_by_session_stamps" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _explode_hits_by_session_stamps"
  exit 2
fi
if ! grep -q "_is_planning_howto_question" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _is_planning_howto_question"
  exit 2
fi
if ! grep -q "_skip_restriction_pack" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _skip_restriction_pack"
  exit 2
fi
if ! grep -q "_use_session_remainders" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _use_session_remainders"
  exit 2
fi
if ! grep -q "_select_session_spans" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _select_session_spans"
  exit 2
fi
if ! grep -q "_fill_chronological_session_neighbors" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _fill_chronological_session_neighbors"
  exit 2
fi
if ! grep -q "_adjacent_span_indexes" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _adjacent_span_indexes"
  exit 2
fi
if ! grep -q "_sort_passages_chronologically" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _sort_passages_chronologically"
  exit 2
fi
if ! grep -q "_pin_timeline_endpoints" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _pin_timeline_endpoints"
  exit 2
fi
if ! grep -q "_is_memory_ie_question" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _is_memory_ie_question"
  exit 2
fi
if ! grep -q "_is_contradiction_probe_question" "$RETRIEVE"; then
  log "REFUSE bounce: $RETRIEVE missing _is_contradiction_probe_question"
  exit 2
fi

log "Stopping loopback uvicorn for retrieve reload; celery stays"
pkill -f "uvicorn src.services.api.app:app" || true
sleep 3
screen -S brainapi-api -X quit >/dev/null 2>&1 || true
sleep 1
screen -dmS brainapi-api bash -lc "cd $ROOT; export ENV=development AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 MONGO_PASSWORD=example NEO4J_PASSWORD=password MONGO_SYSTEM_DATABASE=brainapi_system NEO4J_SINGLE_DATABASE=neo4j MILVUS_SINGLE_DATABASE=brainapi_shared PYTHONUNBUFFERED=1 PYTHONPATH=$ROOT; unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; exec $ROOT/.venv/bin/python -m uvicorn src.services.api.app:app --host 127.0.0.1 --port 8000"
for i in $(seq 1 60); do
  if curl -sf --max-time 3 http://127.0.0.1:8000/docs >/dev/null 2>&1; then
    log "API bounced loopback /docs=200"
    exit 0
  fi
  sleep 1
done
log "API bounce failed: /docs not 200"
exit 1
