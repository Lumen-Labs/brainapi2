#!/usr/bin/env bash
# Create persist-lookup indexes. Never kills celery or the pack waiter.
# Neo4j 2026 requires a label/type on RANGE indexes; untyped (n) and ()-[r]-() are rejected.
set +e
LOG=/data/brainapi/graph-indexes.log
mkdir -p /data/brainapi

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

log "create EVENT.uuid RANGE index"
docker exec brainapi-neo4j cypher-shell -u neo4j -p password \
  "CREATE RANGE INDEX event_uuid IF NOT EXISTS FOR (n:EVENT) ON (n.uuid);"

for lab in PERSON DATE ORGANIZATION LOCATION CONCEPT USER PRODUCT TOOL ACTOR ENTITY PLACE TIME DOCUMENT SESSION TOPIC FEATURE PROJECT ITEM OBJECT INSTRUCTION PHRASE PREFERENCE ACTIVITY BENEFIT ACTION TECHNIQUE RESOURCE SKILL LANGUAGE APPLICATION MATERIAL TIP PLATFORM GOAL PODCAST INGREDIENT APP STRATEGY FOOD; do
  log "create node_uuid_${lab}"
  docker exec brainapi-neo4j cypher-shell -u neo4j -p password \
    "CREATE RANGE INDEX node_uuid_${lab} IF NOT EXISTS FOR (n:${lab}) ON (n.uuid);"
done

for rel in MADE INITIATED PERFORMED EXPERIENCED COVERED TARGETED AFFECTED RESULTED OCCURRED WITHIN OCCURRED_WITHIN HUB_BRIDGE USES SUGGESTED; do
  log "create rel_uuid_${rel}"
  docker exec brainapi-neo4j cypher-shell -u neo4j -p password \
    "CREATE RANGE INDEX rel_uuid_${rel} IF NOT EXISTS FOR ()-[r:${rel}]-() ON (r.uuid);"
done

docker exec brainapi-neo4j cypher-shell -u neo4j -p password --format plain \
  "SHOW INDEXES YIELD name, type, state, populationPercent WHERE name STARTS WITH 'rel_uuid' OR name STARTS WITH 'node_uuid' OR name = 'event_uuid' RETURN name, type, state, populationPercent ORDER BY name;"
log "ensure_graph_indexes done"
