"""
File: /client.py
Created Date: Sunday October 19th 2025
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Monday February 2nd 2026 10:02:37 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, TypedDict
from neo4j import GraphDatabase, Query, READ_ACCESS, WRITE_ACCESS
from neo4j.exceptions import ClientError, TransientError
from src.adapters.interfaces.embeddings import VectorStoreClient
from src.adapters.interfaces.graph import GraphClient, PredicateWithFlowKey
from src.config import config
from src.constants.kg import (
    IdentificationParams,
    Node,
    NodeDict,
    Predicate,
    PredicateDict,
    SearchEntitiesResult,
    SearchRelationshipsResult,
    Triple,
)
from src.lib.cypher_safety import (
    MAX_RAW_QUERY_ROWS,
    RAW_QUERY_TIMEOUT_SECONDS,
    InvalidCypherIdentifier,
    clean_label,
    clean_property_key,
    create_database_query,
    optional_node_labels,
    original_type_properties,
    quote_identifier,
    quote_rel_type,
    quote_rel_types_pattern,
    relationship_as_of_match_clause,
    relationship_changed_in_window_clause,
    require_database_name,
    require_int,
    require_limit,
    require_path_depth,
    static_property_key,
    validate_raw_cypher,
)

from src.core.saving.normalize import normalize_predicate, normalize_value
from src.lib.neo4j import batch
from src.utils.logging import log
from src.utils.serialization.data import always_dict

logger = logging.getLogger(__name__)

_VALIDITY_REL_INDEX_KEYS = (
    "valid_from",
    "valid_to",
    "recorded_at",
    "valid_at",
    "inserted_at",
    "invalid_at",
    "superseded_at",
)
VALIDITY_INDEX_REFRESH_TTL_SECONDS = 60.0
VALIDITY_INDEX_FAIL_BACKOFF_INITIAL_SECONDS = 30.0
VALIDITY_INDEX_FAIL_BACKOFF_MAX_SECONDS = 600.0
CONFLICT_KEY_INDEX_REFRESH_TTL_SECONDS = 60.0
CONFLICT_KEY_INDEX_FAIL_BACKOFF_INITIAL_SECONDS = 30.0
CONFLICT_KEY_INDEX_FAIL_BACKOFF_MAX_SECONDS = 600.0
CONFLICT_KEY_BACKFILL_BATCH = 500
_CONFLICT_KEY_NODE_PROPS = ("uuid", "name_key")
_CONFLICT_KEY_REL_PROPS = ("uuid", "pred_key")


_PRED_KEY_KEEP = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
VALUE_WHITESPACE_CHARS = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0"
    "\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
    "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
)
_VALUE_WHITESPACE_SET = frozenset(VALUE_WHITESPACE_CHARS)


def normalized_predicate_cypher(source_expr: str) -> str:
    """Cypher matching Python ``normalize_predicate`` for an arbitrary string.

    APOC is not a required dependency (raw Cypher also rejects ``apoc.*``), so
    this is an apoc-free reduce over characters: uppercase, map every
    non-[A-Z0-9] character to ``_``, collapse repeats, strip edges.
    """
    src = f"toUpper(coalesce({source_expr}, ''))"
    length = f"size({src})"
    mapped = (
        f"reduce(s = '', i IN range(0, {length} - 1) | "
        f"s + CASE WHEN substring({src}, i, 1) =~ '[A-Z0-9]' "
        f"THEN substring({src}, i, 1) ELSE '_' END)"
    )
    collapsed = (
        f"reduce(t = {mapped}, i IN range(0, {length}) | replace(t, '__', '_'))"
    )
    return (
        f"reduce(s = {collapsed}, j IN range(0, {length}) | "
        "CASE WHEN s STARTS WITH '_' THEN substring(s, 1) "
        "WHEN s ENDS WITH '_' THEN substring(s, 0, size(s) - 1) "
        "ELSE s END)"
    )


def normalized_rel_type_cypher(rel_alias: str = "r") -> str:
    """Cypher expression matching ``normalize_predicate`` for relationship types."""
    return normalized_predicate_cypher(f"type({rel_alias})")


def cypher_normalize_predicate(name: str | None) -> str:
    """Python counterpart of ``normalized_predicate_cypher``.

    Same steps as the Cypher reduce: uppercase, map non-[A-Z0-9] to ``_``,
    collapse repeats, strip edges. Must match ``normalize_predicate``.
    """
    mapped = "".join(
        ch if ch in _PRED_KEY_KEEP else "_" for ch in (name or "").upper()
    )
    collapsed = mapped
    for _ in range(len(collapsed) + 1):
        nxt = collapsed.replace("__", "_")
        if nxt == collapsed:
            break
        collapsed = nxt
    stripped = collapsed
    for _ in range(len(stripped) + 1):
        if stripped.startswith("_"):
            stripped = stripped[1:]
        elif stripped.endswith("_"):
            stripped = stripped[:-1]
        else:
            break
    return stripped


def normalized_value_cypher(
    source_expr: str, whitespace_param: str = "$name_whitespace"
) -> str:
    """Cypher matching Python ``normalize_value``: lower, trim, collapse whitespace.

    APOC is not required. Whitespace characters are passed as ``$name_whitespace``
    so names stay parameterized. After mapping every whitespace rune to a space,
    ``trim`` and collapsing ``'  '`` match ``re.sub(r'\\s+', ' ', text.strip().lower())``.
    """
    src = f"toLower(coalesce({source_expr}, ''))"
    length = f"size({src})"
    mapped = (
        f"reduce(s = '', i IN range(0, {length} - 1) | "
        f"s + CASE WHEN {whitespace_param} CONTAINS substring({src}, i, 1) "
        f"THEN ' ' ELSE substring({src}, i, 1) END)"
    )
    collapsed = (
        f"reduce(t = {mapped}, i IN range(0, {length}) | replace(t, '  ', ' '))"
    )
    return f"trim({collapsed})"


def cypher_normalize_value(text: str | None) -> str:
    """Python counterpart of ``normalized_value_cypher``.

    Same steps as the Cypher reduce: lowercase, map whitespace to space,
    collapse repeats, trim. Must match ``normalize_value``.
    """
    mapped = "".join(
        " " if ch in _VALUE_WHITESPACE_SET else ch for ch in (text or "").lower()
    )
    collapsed = mapped
    for _ in range(len(collapsed) + 1):
        nxt = collapsed.replace("  ", " ")
        if nxt == collapsed:
            break
        collapsed = nxt
    return collapsed.strip()


def stored_or_computed_pred_key(rel_alias: str = "r") -> str:
    """Prefer the write-time ``pred_key``; fall back to the Cypher reduce.

    ``CASE WHEN`` is lazy so a stored key does not still pay the reduce.
    """
    return (
        "CASE WHEN "
        + rel_alias
        + "['pred_key'] IS NOT NULL THEN "
        + rel_alias
        + "['pred_key'] ELSE "
        + normalized_rel_type_cypher(rel_alias)
        + " END"
    )


def name_key_match_clause(node_alias: str = "n") -> str:
    """Match stored ``name_key``, or the Cypher reduce when the key is missing."""
    return (
        "("
        + node_alias
        + "['name_key'] IN $subject_names OR ("
        + node_alias
        + "['name_key'] IS NULL AND "
        + normalized_value_cypher(node_alias + "['name']")
        + " IN $subject_names))"
    )


def _validity_index_now() -> float:
    return time.monotonic()


@dataclass
class _ValidityIndexState:
    indexed: set[str] = field(default_factory=set)
    pending: set[str] = field(default_factory=set)
    failed_until: dict[str, float] = field(default_factory=dict)
    failed_backoff: dict[str, float] = field(default_factory=dict)
    logged_failures: set[str] = field(default_factory=set)
    last_refresh: float = 0.0
    stale: bool = True


_validity_index_lock = threading.Lock()
_VALIDITY_INDEX_CACHE: dict[str, _ValidityIndexState] = {}
_uuid_constraint_lock = threading.Lock()
_UUID_CONSTRAINT_READY: set[str] = set()
_UUID_REL_INDEXED: set[tuple[str, str]] = set()
_UUID_REL_FAILED_UNTIL: dict[tuple[str, str], float] = {}
_UUID_REL_FAILED_BACKOFF: dict[tuple[str, str], float] = {}


def reset_validity_index_cache() -> None:
    """Drop process-level validity-index setup state. Tests only."""
    with _validity_index_lock:
        _VALIDITY_INDEX_CACHE.clear()
    with _uuid_constraint_lock:
        _UUID_CONSTRAINT_READY.clear()
        _UUID_REL_INDEXED.clear()
        _UUID_REL_FAILED_UNTIL.clear()
        _UUID_REL_FAILED_BACKOFF.clear()


@dataclass
class _ConflictKeyIndexState:
    node_indexed: set[str] = field(default_factory=set)
    rel_indexed: set[str] = field(default_factory=set)
    node_pending: set[str] = field(default_factory=set)
    rel_pending: set[str] = field(default_factory=set)
    node_failed_until: dict[str, float] = field(default_factory=dict)
    rel_failed_until: dict[str, float] = field(default_factory=dict)
    node_failed_backoff: dict[str, float] = field(default_factory=dict)
    rel_failed_backoff: dict[str, float] = field(default_factory=dict)
    logged_failures: set[str] = field(default_factory=set)
    last_refresh: float = 0.0
    stale: bool = True


_conflict_key_index_lock = threading.Lock()
_CONFLICT_KEY_INDEX_CACHE: dict[str, _ConflictKeyIndexState] = {}


def reset_conflict_key_index_cache() -> None:
    """Drop process-level conflict-key index state. Tests only."""
    with _conflict_key_index_lock:
        _CONFLICT_KEY_INDEX_CACHE.clear()


def _conflict_key_index_state(database: str) -> _ConflictKeyIndexState:
    state = _CONFLICT_KEY_INDEX_CACHE.get(database)
    if state is None:
        state = _ConflictKeyIndexState()
        _CONFLICT_KEY_INDEX_CACHE[database] = state
    return state


def _validity_index_state(database: str) -> _ValidityIndexState:
    state = _VALIDITY_INDEX_CACHE.get(database)
    if state is None:
        state = _ValidityIndexState()
        _VALIDITY_INDEX_CACHE[database] = state
    return state


def _jsonable_neo4j_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable_neo4j_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_neo4j_value(item) for item in value]
    iso = getattr(value, "isoformat", None)
    if callable(iso) and not isinstance(value, str):
        try:
            text = iso()
        except TypeError:
            return value
        if isinstance(text, str):
            return text.replace("+00:00", "Z") if text.endswith("+00:00") else text
    return value


def _is_homogeneous_neo4j_list(items: list) -> bool:
    """True when every item is the same non-null Neo4j primitive type."""
    if not items:
        return True
    kind = type(items[0])
    if kind not in (bool, int, float, str):
        return False
    return all(type(item) is kind for item in items)


class _RawQueryResult:
    def __init__(self, records: list[Any], keys: list[str], truncated: bool):
        self.records = records
        self._keys = keys
        self.truncated = truncated

    def keys(self) -> list[str]:
        return self._keys


def _created_flag_from_result(result) -> bool:
    records = getattr(result, "records", None) or []
    if not records:
        return False
    record = records[0]
    getter = getattr(record, "get", None)
    if callable(getter):
        value = getter("created", False)
    elif isinstance(record, dict):
        value = record.get("created", False)
    else:
        try:
            value = record["created"]
        except Exception:
            return False
    return bool(value)


class Neo4jClient(GraphClient):
    """
    Neo4j client with support for multiple databases.
    """

    def __init__(self):
        self.driver = GraphDatabase.driver(
            f"bolt://{config.neo4j.host}:{config.neo4j.port}",
            auth=(config.neo4j.username, config.neo4j.password),
            connection_timeout=30,
            max_connection_lifetime=300,
            connection_acquisition_timeout=60,
            warn_notification_severity="OFF",
            notifications_min_severity="OFF",
        )

    def execute_operation(self, operation: str, brain_id: str) -> Any:
        """
        Execute caller-supplied Cypher against the caller's brain database.

        Default is a READ access-mode session with a timeout and result cap so
        writes, DELETE, and admin procedures fail. GRAPH_RAW_WRITE_ENABLED=true
        switches the session to WRITE while still confining the query to this
        brain and rejecting USE / database admin / CALL dbms.*.
        """
        db = require_database_name(brain_id)
        query_text = validate_raw_cypher(operation)
        write_enabled = bool(getattr(config, "graph_raw_write_enabled", False))
        access_mode = WRITE_ACCESS if write_enabled else READ_ACCESS
        records: list[Any] = []
        keys: list[str] = []
        truncated = False
        with self.driver.session(
            database=db,
            default_access_mode=access_mode,
        ) as session:
            result = session.run(
                Query(query_text, timeout=RAW_QUERY_TIMEOUT_SECONDS)
            )
            keys = list(result.keys())
            for index, record in enumerate(result):
                if index >= MAX_RAW_QUERY_ROWS:
                    truncated = True
                    break
                records.append(record)
            consume = getattr(result, "consume", None)
            if callable(consume):
                consume()
        if write_enabled:
            self._mark_validity_indexes_stale(db)
        return _RawQueryResult(records=records, keys=keys, truncated=truncated)

    def ensure_database(self, database: str) -> None:
        """
        Ensure a database exists.
        """
        database = require_database_name(database)
        if self._verify_database_accessible(database):
            self._ensure_graph_indexes(database)
            return

        try:
            cypher_query = create_database_query(database)
            self.driver.execute_query(cypher_query, database_="system")
        except Exception as e:
            error_msg = str(e).lower()
            if (
                "already exists" in error_msg
                or "not supported in community edition" in error_msg
                or "unsupported administration command" in error_msg
            ):
                pass
            else:
                raise

        retries = 0
        max_wait_retries = 30
        while retries < max_wait_retries:
            if self._verify_database_accessible(database):
                self._ensure_graph_indexes(database)
                return
            time.sleep(0.2)
            retries += 1

        if not self._verify_database_accessible(database):
            raise RuntimeError(
                f"Database '{database}' could not be created or is not accessible. "
                "If using Neo4j Community Edition, you can only use the default 'neo4j' database."
            )
        self._ensure_graph_indexes(database)

    def _relationship_types(self, database: str) -> list[str] | None:
        try:
            result = self.driver.execute_query(
                "CALL db.relationshipTypes() YIELD relationshipType "
                "RETURN relationshipType",
                database_=database,
            )
        except Exception:
            return None
        names: list[str] = []
        for record in getattr(result, "records", None) or []:
            getter = getattr(record, "get", None)
            name = getter("relationshipType") if callable(getter) else None
            if name:
                names.append(str(name))
        return names

    def _mark_validity_indexes_stale(self, database: str) -> None:
        database = require_database_name(database)
        with _validity_index_lock:
            _validity_index_state(database).stale = True
        with _conflict_key_index_lock:
            _conflict_key_index_state(database).stale = True

    def _note_written_relationship_type(self, database: str, rel_type: str) -> None:
        database = require_database_name(database)
        try:
            name = clean_label(rel_type)
        except InvalidCypherIdentifier:
            return
        now = _validity_index_now()
        with _validity_index_lock:
            state = _validity_index_state(database)
            if name in state.indexed:
                return
            until = state.failed_until.get(name)
            if until is not None and now < until:
                return
            state.pending.add(name)

    def _ensure_validity_indexes(
        self,
        database: str,
        *,
        force: bool = False,
        pending_only: bool = False,
    ) -> None:
        database = require_database_name(database)
        now = _validity_index_now()
        with _validity_index_lock:
            state = _validity_index_state(database)
            pending = set(state.pending)
            retryable = {
                rel_type
                for rel_type, until in state.failed_until.items()
                if now >= until
            }
            refresh_all = (not pending_only) and (
                force
                or state.stale
                or state.last_refresh <= 0.0
                or (now - state.last_refresh) >= VALIDITY_INDEX_REFRESH_TTL_SECONDS
            )
            if not refresh_all and not pending and not retryable:
                return
            if not refresh_all:
                state.pending.clear()
        types: set[str] = set(pending) | retryable
        if refresh_all:
            listed = self._relationship_types(database)
            with _validity_index_lock:
                state = _validity_index_state(database)
                pending = set(state.pending)
                state.pending.clear()
                retryable = {
                    rel_type
                    for rel_type, until in state.failed_until.items()
                    if _validity_index_now() >= until
                }
                if listed is None:
                    state.stale = True
                    types = pending | retryable
                else:
                    state.last_refresh = _validity_index_now()
                    state.stale = False
                    types = set(listed) | pending | retryable
        if types:
            self._create_validity_indexes_for_types(database, types)

    def _record_validity_index_failure(
        self, database: str, rel_type: str, error: BaseException
    ) -> None:
        now = _validity_index_now()
        should_log = False
        with _validity_index_lock:
            state = _validity_index_state(database)
            backoff = state.failed_backoff.get(
                rel_type, VALIDITY_INDEX_FAIL_BACKOFF_INITIAL_SECONDS
            )
            state.failed_until[rel_type] = now + backoff
            state.failed_backoff[rel_type] = min(
                backoff * 2, VALIDITY_INDEX_FAIL_BACKOFF_MAX_SECONDS
            )
            if rel_type not in state.logged_failures:
                state.logged_failures.add(rel_type)
                should_log = True
        if should_log:
            logger.warning(
                "validity range index setup failed database=%s relationship_type=%s error=%s",
                database,
                rel_type,
                error,
            )

    def _create_validity_indexes_for_types(
        self, database: str, rel_types: set[str]
    ) -> None:
        now = _validity_index_now()
        work: list[tuple[str, str]] = []
        with _validity_index_lock:
            state = _validity_index_state(database)
            for rel_type in rel_types:
                if not rel_type or rel_type in state.indexed:
                    continue
                until = state.failed_until.get(rel_type)
                if until is not None and now < until:
                    continue
                try:
                    work.append((rel_type, quote_rel_type(rel_type)))
                except InvalidCypherIdentifier:
                    continue
        for rel_type, quoted_type in work:
            type_stem = clean_label(rel_type)[:80]
            created = True
            failure: BaseException | None = None
            for key in _VALIDITY_REL_INDEX_KEYS:
                name = quote_identifier("rel_" + type_stem + "_" + key)
                prop = static_property_key(key)
                query = (
                    "CREATE RANGE INDEX "
                    + name
                    + " IF NOT EXISTS FOR ()-[r:"
                    + quoted_type
                    + "]-() ON (r."
                    + prop
                    + ")"
                )
                try:
                    self.driver.execute_query(query, database_=database)
                except Exception as exc:
                    created = False
                    failure = exc
                    continue
            if created:
                with _validity_index_lock:
                    state = _validity_index_state(database)
                    state.indexed.add(rel_type)
                    state.failed_until.pop(rel_type, None)
                    state.failed_backoff.pop(rel_type, None)
                continue
            if failure is not None:
                self._record_validity_index_failure(database, rel_type, failure)

    def audit_duplicate_uuids(self, database: str) -> dict[str, list[dict[str, Any]]]:
        database = require_database_name(database)
        duplicates = {"nodes": [], "relationships": []}
        queries = {
            "nodes": (
                "MATCH (n) WHERE n.uuid IS NOT NULL "
                "WITH n.uuid AS uuid, count(*) AS copies "
                "WHERE copies > 1 RETURN uuid, copies"
            ),
            "relationships": (
                "MATCH ()-[r]->() WHERE r.uuid IS NOT NULL "
                "WITH r.uuid AS uuid, count(*) AS copies "
                "WHERE copies > 1 RETURN uuid, copies"
            ),
        }
        for kind, query in queries.items():
            try:
                result = self.driver.execute_query(query, database_=database)
            except Exception:
                logger.exception("Neo4j uuid audit failed database=%s kind=%s", database, kind)
                continue
            for record in getattr(result, "records", None) or []:
                getter = getattr(record, "get", None)
                if not callable(getter):
                    continue
                duplicates[kind].append({
                    "uuid": getter("uuid"),
                    "copies": getter("copies"),
                })
        return duplicates

    def _ensure_uuid_constraints(self, database: str) -> None:
        database = require_database_name(database)
        with _uuid_constraint_lock:
            ready = database in _UUID_CONSTRAINT_READY
        if ready:
            now = _validity_index_now()
            retry: list[str] = []
            with _uuid_constraint_lock:
                for (failed_db, rel_type), until in list(_UUID_REL_FAILED_UNTIL.items()):
                    if failed_db == database and now >= until:
                        retry.append(rel_type)
            for rel_type in retry:
                self._ensure_uuid_index_for_rel_type(database, rel_type)
            return
        duplicates = self.audit_duplicate_uuids(database)
        labels = self._node_labels(database) or []
        rel_types = self._relationship_types(database) or []
        for label in labels:
            try:
                quoted = quote_identifier(clean_label(label), kind="label")
            except InvalidCypherIdentifier:
                continue
            index_name = quote_identifier("node_" + clean_label(label)[:80] + "_uuid")
            try:
                self.driver.execute_query(
                    "CREATE RANGE INDEX "
                    + index_name
                    + " IF NOT EXISTS FOR (n:"
                    + quoted
                    + ") ON (n.uuid)",
                    database_=database,
                )
            except Exception:
                logger.exception("Neo4j uuid index failed database=%s label=%s", database, label)
            if duplicates["nodes"]:
                continue
            constraint = quote_identifier("node_" + clean_label(label)[:80] + "_uuid_unique")
            try:
                self.driver.execute_query(
                    "CREATE CONSTRAINT "
                    + constraint
                    + " IF NOT EXISTS FOR (n:"
                    + quoted
                    + ") REQUIRE n.uuid IS UNIQUE",
                    database_=database,
                )
            except Exception:
                logger.exception(
                    "Neo4j uuid constraint failed database=%s label=%s", database, label
                )
        for rel_type in rel_types:
            self._ensure_uuid_index_for_rel_type(
                database, rel_type, duplicates=duplicates
            )
        if duplicates["nodes"] or duplicates["relationships"]:
            logger.warning(
                "Neo4j uuid duplicates left unchanged database=%s nodes=%s relationships=%s",
                database,
                duplicates["nodes"],
                duplicates["relationships"],
            )
        with _uuid_constraint_lock:
            _UUID_CONSTRAINT_READY.add(database)

    def _ensure_uuid_index_for_rel_type(
        self,
        database: str,
        rel_type: str,
        *,
        duplicates: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        database = require_database_name(database)
        try:
            name = clean_label(rel_type)
            quoted_type = quote_rel_type(rel_type)
        except InvalidCypherIdentifier:
            return
        key = (database, name)
        now = _validity_index_now()
        with _uuid_constraint_lock:
            if key in _UUID_REL_INDEXED:
                return
            until = _UUID_REL_FAILED_UNTIL.get(key)
            if until is not None and now < until:
                return
        index_name = quote_identifier("rel_" + name[:80] + "_uuid")
        try:
            self.driver.execute_query(
                "CREATE RANGE INDEX "
                + index_name
                + " IF NOT EXISTS FOR ()-[r:"
                + quoted_type
                + "]-() ON (r.uuid)",
                database_=database,
            )
        except Exception:
            logger.exception(
                "Neo4j uuid index failed database=%s type=%s", database, rel_type
            )
            with _uuid_constraint_lock:
                backoff = _UUID_REL_FAILED_BACKOFF.get(
                    key, VALIDITY_INDEX_FAIL_BACKOFF_INITIAL_SECONDS
                )
                _UUID_REL_FAILED_UNTIL[key] = _validity_index_now() + backoff
                _UUID_REL_FAILED_BACKOFF[key] = min(
                    backoff * 2, VALIDITY_INDEX_FAIL_BACKOFF_MAX_SECONDS
                )
            return
        if duplicates is None or not duplicates["relationships"]:
            constraint = quote_identifier("rel_" + name[:80] + "_uuid_unique")
            try:
                self.driver.execute_query(
                    "CREATE CONSTRAINT "
                    + constraint
                    + " IF NOT EXISTS FOR ()-[r:"
                    + quoted_type
                    + "]-() REQUIRE r.uuid IS UNIQUE",
                    database_=database,
                )
            except Exception:
                logger.exception(
                    "Neo4j uuid constraint failed database=%s type=%s", database, rel_type
                )
        with _uuid_constraint_lock:
            _UUID_REL_INDEXED.add(key)
            _UUID_REL_FAILED_UNTIL.pop(key, None)
            _UUID_REL_FAILED_BACKOFF.pop(key, None)

    def _ensure_graph_indexes(self, database: str) -> None:
        self._ensure_validity_indexes(database)
        self._ensure_conflict_key_indexes(database)
        self._ensure_uuid_constraints(database)

    def _node_labels(self, database: str) -> list[str] | None:
        try:
            result = self.driver.execute_query(
                "CALL db.labels() YIELD label RETURN label",
                database_=database,
            )
        except Exception:
            return None
        names: list[str] = []
        for record in getattr(result, "records", None) or []:
            getter = getattr(record, "get", None)
            name = getter("label") if callable(getter) else None
            if name:
                names.append(str(name))
        return names

    def _note_written_node_label(self, database: str, label: str) -> None:
        database = require_database_name(database)
        try:
            name = clean_label(label)
        except InvalidCypherIdentifier:
            return
        now = _validity_index_now()
        with _conflict_key_index_lock:
            state = _conflict_key_index_state(database)
            if name in state.node_indexed:
                return
            until = state.node_failed_until.get(name)
            if until is not None and now < until:
                return
            state.node_pending.add(name)

    def _note_written_conflict_rel_type(self, database: str, rel_type: str) -> None:
        database = require_database_name(database)
        try:
            name = clean_label(rel_type)
        except InvalidCypherIdentifier:
            return
        now = _validity_index_now()
        with _conflict_key_index_lock:
            state = _conflict_key_index_state(database)
            if name in state.rel_indexed:
                return
            until = state.rel_failed_until.get(name)
            if until is not None and now < until:
                return
            state.rel_pending.add(name)

    def _record_conflict_key_index_failure(
        self, database: str, kind: str, token: str, error: BaseException
    ) -> None:
        now = _validity_index_now()
        log_key = kind + ":" + token
        should_log = False
        with _conflict_key_index_lock:
            state = _conflict_key_index_state(database)
            if kind == "node":
                backoff = state.node_failed_backoff.get(
                    token, CONFLICT_KEY_INDEX_FAIL_BACKOFF_INITIAL_SECONDS
                )
                state.node_failed_until[token] = now + backoff
                state.node_failed_backoff[token] = min(
                    backoff * 2, CONFLICT_KEY_INDEX_FAIL_BACKOFF_MAX_SECONDS
                )
            else:
                backoff = state.rel_failed_backoff.get(
                    token, CONFLICT_KEY_INDEX_FAIL_BACKOFF_INITIAL_SECONDS
                )
                state.rel_failed_until[token] = now + backoff
                state.rel_failed_backoff[token] = min(
                    backoff * 2, CONFLICT_KEY_INDEX_FAIL_BACKOFF_MAX_SECONDS
                )
            if log_key not in state.logged_failures:
                state.logged_failures.add(log_key)
                should_log = True
        if should_log:
            logger.warning(
                "conflict-key range index setup failed database=%s kind=%s token=%s error=%s",
                database,
                kind,
                token,
                error,
            )

    def _ensure_conflict_key_indexes(
        self,
        database: str,
        *,
        force: bool = False,
        pending_only: bool = False,
    ) -> None:
        database = require_database_name(database)
        now = _validity_index_now()
        with _conflict_key_index_lock:
            state = _conflict_key_index_state(database)
            node_pending = set(state.node_pending)
            rel_pending = set(state.rel_pending)
            node_retryable = {
                name
                for name, until in state.node_failed_until.items()
                if now >= until
            }
            rel_retryable = {
                name
                for name, until in state.rel_failed_until.items()
                if now >= until
            }
            refresh_all = (not pending_only) and (
                force
                or state.stale
                or state.last_refresh <= 0.0
                or (now - state.last_refresh) >= CONFLICT_KEY_INDEX_REFRESH_TTL_SECONDS
            )
            if (
                not refresh_all
                and not node_pending
                and not rel_pending
                and not node_retryable
                and not rel_retryable
            ):
                return
            if not refresh_all:
                state.node_pending.clear()
                state.rel_pending.clear()
        node_types: set[str] = set(node_pending) | node_retryable
        rel_types: set[str] = set(rel_pending) | rel_retryable
        if refresh_all:
            listed_labels = self._node_labels(database)
            listed_rels = self._relationship_types(database)
            with _conflict_key_index_lock:
                state = _conflict_key_index_state(database)
                node_pending = set(state.node_pending)
                rel_pending = set(state.rel_pending)
                state.node_pending.clear()
                state.rel_pending.clear()
                now = _validity_index_now()
                node_retryable = {
                    name
                    for name, until in state.node_failed_until.items()
                    if now >= until
                }
                rel_retryable = {
                    name
                    for name, until in state.rel_failed_until.items()
                    if now >= until
                }
                if listed_labels is None or listed_rels is None:
                    state.stale = True
                    node_types = node_pending | node_retryable
                    rel_types = rel_pending | rel_retryable
                else:
                    state.last_refresh = now
                    state.stale = False
                    node_types = set(listed_labels) | node_pending | node_retryable
                    rel_types = set(listed_rels) | rel_pending | rel_retryable
        if node_types:
            self._create_conflict_key_node_indexes(database, node_types)
        if rel_types:
            self._create_conflict_key_rel_indexes(database, rel_types)

    def _create_conflict_key_node_indexes(
        self, database: str, labels: set[str]
    ) -> None:
        now = _validity_index_now()
        work: list[tuple[str, str]] = []
        with _conflict_key_index_lock:
            state = _conflict_key_index_state(database)
            for label in labels:
                if not label or label in state.node_indexed:
                    continue
                until = state.node_failed_until.get(label)
                if until is not None and now < until:
                    continue
                try:
                    work.append((label, quote_identifier(clean_label(label), kind="label")))
                except InvalidCypherIdentifier:
                    continue
        for label, quoted in work:
            stem = clean_label(label)[:80]
            created = True
            failure: BaseException | None = None
            for key in _CONFLICT_KEY_NODE_PROPS:
                name = quote_identifier("node_" + stem + "_" + key)
                prop = static_property_key(key)
                query = (
                    "CREATE RANGE INDEX "
                    + name
                    + " IF NOT EXISTS FOR (n:"
                    + quoted
                    + ") ON (n."
                    + prop
                    + ")"
                )
                try:
                    self.driver.execute_query(query, database_=database)
                except Exception as exc:
                    created = False
                    failure = exc
                    continue
            if created:
                with _conflict_key_index_lock:
                    state = _conflict_key_index_state(database)
                    state.node_indexed.add(label)
                    state.node_failed_until.pop(label, None)
                    state.node_failed_backoff.pop(label, None)
                continue
            if failure is not None:
                self._record_conflict_key_index_failure(
                    database, "node", label, failure
                )

    def _create_conflict_key_rel_indexes(
        self, database: str, rel_types: set[str]
    ) -> None:
        now = _validity_index_now()
        work: list[tuple[str, str]] = []
        with _conflict_key_index_lock:
            state = _conflict_key_index_state(database)
            for rel_type in rel_types:
                if not rel_type or rel_type in state.rel_indexed:
                    continue
                until = state.rel_failed_until.get(rel_type)
                if until is not None and now < until:
                    continue
                try:
                    work.append((rel_type, quote_rel_type(rel_type)))
                except InvalidCypherIdentifier:
                    continue
        for rel_type, quoted_type in work:
            stem = clean_label(rel_type)[:80]
            created = True
            failure: BaseException | None = None
            for key in _CONFLICT_KEY_REL_PROPS:
                name = quote_identifier("rel_" + stem + "_" + key)
                prop = static_property_key(key)
                query = (
                    "CREATE RANGE INDEX "
                    + name
                    + " IF NOT EXISTS FOR ()-[r:"
                    + quoted_type
                    + "]-() ON (r."
                    + prop
                    + ")"
                )
                try:
                    self.driver.execute_query(query, database_=database)
                except Exception as exc:
                    created = False
                    failure = exc
                    continue
            if created:
                with _conflict_key_index_lock:
                    state = _conflict_key_index_state(database)
                    state.rel_indexed.add(rel_type)
                    state.rel_failed_until.pop(rel_type, None)
                    state.rel_failed_backoff.pop(rel_type, None)
                continue
            if failure is not None:
                self._record_conflict_key_index_failure(
                    database, "rel", rel_type, failure
                )

    def backfill_conflict_keys(
        self,
        brain_id: str,
        *,
        batch_size: int = CONFLICT_KEY_BACKFILL_BATCH,
        max_batches: int | None = None,
    ) -> dict[str, int]:
        """Fill missing ``name_key`` / ``pred_key``. Idempotent; never overwrites."""
        database = require_database_name(brain_id)
        limit = require_int(
            batch_size, name="batch_size", minimum=1, maximum=10_000
        )
        nodes_updated = 0
        rels_updated = 0
        batches = 0
        while max_batches is None or batches < max_batches:
            node_count = self._backfill_name_key_batch(database, limit)
            rel_count = self._backfill_pred_key_batch(database, limit)
            nodes_updated += node_count
            rels_updated += rel_count
            batches += 1
            if node_count == 0 and rel_count == 0:
                break
        return {
            "nodes": nodes_updated,
            "relationships": rels_updated,
            "batches": batches,
        }

    def _backfill_name_key_batch(self, database: str, limit: int) -> int:
        result = self.driver.execute_query(
            "MATCH (n) WHERE n['name_key'] IS NULL\n"
            "RETURN elementId(n) AS eid, n['name'] AS name\n"
            "LIMIT $limit",
            parameters_={"limit": limit},
            database_=database,
        )
        rows = []
        for record in getattr(result, "records", None) or []:
            getter = getattr(record, "get", None)
            eid = getter("eid") if callable(getter) else None
            if not eid:
                continue
            name = getter("name") if callable(getter) else None
            rows.append({"eid": eid, "name_key": normalize_value(name)})
        if not rows:
            return 0
        self.driver.execute_query(
            "UNWIND $rows AS row\n"
            "MATCH (n) WHERE elementId(n) = row.eid\n"
            "SET n['name_key'] = row.name_key",
            parameters_={"rows": rows},
            database_=database,
        )
        return len(rows)

    def _backfill_pred_key_batch(self, database: str, limit: int) -> int:
        result = self.driver.execute_query(
            "MATCH ()-[r]->() WHERE r['pred_key'] IS NULL\n"
            "RETURN elementId(r) AS eid, type(r) AS rel_type\n"
            "LIMIT $limit",
            parameters_={"limit": limit},
            database_=database,
        )
        rows = []
        for record in getattr(result, "records", None) or []:
            getter = getattr(record, "get", None)
            eid = getter("eid") if callable(getter) else None
            if not eid:
                continue
            rel_type = getter("rel_type") if callable(getter) else None
            rows.append({"eid": eid, "pred_key": normalize_predicate(rel_type)})
        if not rows:
            return 0
        self.driver.execute_query(
            "UNWIND $rows AS row\n"
            "MATCH ()-[r]->() WHERE elementId(r) = row.eid\n"
            "SET r['pred_key'] = row.pred_key",
            parameters_={"rows": rows},
            database_=database,
        )
        return len(rows)

    def clear_brain_data(self, brain_id: str) -> None:
        if not self._verify_database_accessible(brain_id):
            return
        self.driver.execute_query(
            "MATCH (node) DETACH DELETE node",
            database_=brain_id,
        )

    def _verify_database_accessible(self, database: str) -> bool:
        """
        Verify that a database is accessible by executing a simple query.
        """
        database = require_database_name(database)
        try:
            self.driver.execute_query("RETURN 1 AS test", database_=database)
            return True
        except ClientError as e:
            error_code = getattr(e, "code", None)
            if error_code == "Neo.ClientError.Database.DatabaseNotFound":
                return False
            raise

    def _execute_query_with_retry(
        self,
        query: str,
        database: str,
        max_retries: int = 3,
        retry_delay: float = 0.1,
        parameters: Optional[dict] = None,
        *,
        retry_transient: bool = False,
        result_transformer=None,
    ):
        """
        Retry missing databases, plus bounded transient retries for batch writes.
        Verifies database accessibility instead of using sleep.
        """
        last_exception = None
        params = parameters or {}
        options = {"result_transformer_": result_transformer} if result_transformer else {}
        for attempt in range(max_retries):
            try:
                return self.driver.execute_query(
                    query, parameters_=params, database_=database, **options
                )
            except (ClientError, TransientError) as e:
                error_code = getattr(e, "code", None)
                if retry_transient and (
                    isinstance(e, TransientError)
                    or error_code == "Neo.TransientError.Transaction.DeadlockDetected"
                ):
                    if attempt + 1 == max_retries:
                        raise
                    time.sleep(min(1.0, retry_delay * 2**attempt))
                    continue
                if error_code == "Neo.ClientError.Database.DatabaseNotFound":
                    last_exception = e
                    if attempt < max_retries - 1:
                        self.ensure_database(database)
                        retries = 0
                        while retries < 10 and not self._verify_database_accessible(
                            database
                        ):
                            time.sleep(retry_delay)
                            retries += 1
                        continue
                raise
        if last_exception:
            raise last_exception

    def _run_query(
        self,
        query: str,
        brain_id: str,
        parameters: Optional[dict] = None,
        *,
        retry: bool = False,
        ensure: bool = True,
    ):
        if ensure:
            self.ensure_database(brain_id)
        else:
            require_database_name(brain_id)
        params = parameters or {}
        if retry:
            return self._execute_query_with_retry(query, brain_id, parameters=params)
        return self.driver.execute_query(
            query, parameters_=params, database_=brain_id
        )

    @property
    def graphdb_type(self) -> str:
        """
        Get the type of graph database.
        """
        return "neo4j"

    @property
    def graphdb_description(self) -> str:
        """
        Get the description of the graph database.
        It is used to let the agent know which syntax to use.
        """
        return (
            "The graph database is Neo4j. Cypher is the language used to operate with it. "
            "Raw queries are read-only by default against the caller's brain database, "
            "with a timeout and result-size cap. USE, CALL dbms.*, and database admin "
            "are always rejected. Writes and DELETE are rejected unless "
            "GRAPH_RAW_WRITE_ENABLED is on. Use structured graph tools to mutate the graph."
        )

    def _clean_labels(self, labels: list[str]) -> list[str]:
        """
        Clean labels to be used in a Cypher query.
        """
        return [clean_label(label) for label in labels]

    def _quoted_labels(self, labels: list[str]) -> str:
        return ":".join(
            quote_identifier(label, kind="label") for label in self._clean_labels(labels)
        )

    def _quoted_rel_type(self, name: str) -> str:
        cleaned = self._clean_labels([name])[0]
        return quote_identifier(cleaned, kind="relationship type")

    def _clean_property_key(self, property_key: str) -> str:
        """
        Clean a property key to be used in a Cypher query.
        """
        return clean_property_key(property_key)

    def _format_property_key(self, property_key: str) -> str:
        """
        Format a property key for use in a Cypher query, including sanitization and quoting.
        """
        return quote_identifier(self._clean_property_key(property_key), kind="property key")

    def _format_value(self, value: Any) -> str:
        """Deprecated: values must be passed as query parameters, not interpolated."""
        raise RuntimeError(
            "Cypher values must be passed as query parameters; do not interpolate them"
        )

    def _bind_property_value(self, value: Any) -> Any:
        """Coerce a value to a Neo4j-storable property (no nested maps)."""
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, datetime):
            return value
        if isinstance(value, (list, tuple)):
            items = list(value)
            if items and all(hasattr(item, "model_dump") for item in items):
                return json.dumps(
                    [item.model_dump(mode="json") for item in items],
                    default=str,
                )
            if _is_homogeneous_neo4j_list(items):
                return items
            return json.dumps(items, default=str)
        if hasattr(value, "model_dump"):
            return json.dumps(value.model_dump(mode="json"), default=str)
        if isinstance(value, dict):
            return json.dumps(value, default=str)
        try:
            return json.dumps(value, default=str)
        except TypeError:
            return str(value)

    def _neo4j_property_value(self, value: Any) -> Any:
        """Bind a property, storing datetimes as canonical ISO UTC strings."""
        if isinstance(value, datetime):
            from src.core.saving.validity import format_instant

            return format_instant(value)
        return self._bind_property_value(value)

    def _relationship_property_primitives(
        self, properties: Optional[dict]
    ) -> dict[str, Any]:
        from src.core.saving.validity import validity_props_from_mapping

        props = dict(properties or {})
        extra: dict[str, Any] = {}
        extra.update(validity_props_from_mapping(props))
        for key in (
            "valid_at",
            "invalid_at",
            "source_timestamp",
            "source_chunk_ids",
            "v_id",
            "deprecated",
        ):
            if props.get(key) not in (None, "", []) and key not in extra:
                extra[key] = self._neo4j_property_value(props[key])
        from src.core.verification.facts import is_reserved_verification_key

        for key, value in props.items():
            cleaned = self._clean_property_key(key)
            if (
                key in extra
                or cleaned in extra
                or key == "uuid"
                or cleaned == "uuid"
                or is_reserved_verification_key(key)
                or is_reserved_verification_key(cleaned)
                or value in (None, "", {}, [])
            ):
                continue
            extra[cleaned] = self._neo4j_property_value(value)
        return extra

    def _python_value(self, value: Any) -> Any:
        """Convert Neo4j driver values (temporals, maps) into Python objects."""
        if value is None or isinstance(value, (bool, int, float, str, bytes)):
            return value
        to_native = getattr(value, "to_native", None)
        if callable(to_native):
            try:
                value = to_native()
            except Exception:
                return str(value)
        if isinstance(value, datetime):
            return value
        if isinstance(value, dict):
            return {str(key): self._python_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._python_value(item) for item in value]
        items = getattr(value, "items", None)
        if callable(items):
            try:
                return {
                    str(key): self._python_value(item) for key, item in items()
                }
            except Exception:
                return str(value)
        return value

    def _python_properties(self, value: Any) -> dict:
        if not value:
            return {}
        if isinstance(value, str):
            value = always_dict(value)
        coerced = self._python_value(value)
        return coerced if isinstance(coerced, dict) else {}

    def _python_datetime(
        self, value: Any, *, default: datetime | None = None
    ) -> datetime | None:
        if value is None or value == "":
            return default
        coerced = self._python_value(value)
        if isinstance(coerced, datetime):
            return coerced
        if isinstance(coerced, str):
            try:
                return datetime.fromisoformat(coerced.replace("Z", "+00:00"))
            except ValueError:
                return default
        return default

    def _decode_observations(self, value: Any) -> list | None:
        if value is None:
            return None
        if value == "":
            return []
        coerced = self._python_value(value)
        if isinstance(coerced, str):
            try:
                coerced = json.loads(coerced)
            except Exception:
                return None
        if isinstance(coerced, list):
            return coerced
        return None

    def _stored_happened_at(self, value: Any) -> str | None:
        if value in (None, ""):
            return None
        parsed = self._python_datetime(value)
        if parsed is None:
            return None
        return parsed.isoformat()

    def _record_field(self, record: Any, key: str, default: Any = None) -> Any:
        if record is None:
            return default
        getter = getattr(record, "get", None)
        if callable(getter):
            try:
                return getter(key, default)
            except TypeError:
                try:
                    value = getter(key)
                except Exception:
                    return default
                return default if value is None else value
            except Exception:
                return default
        if isinstance(record, dict):
            return record.get(key, default)
        return default

    def _node_from_stored_fields(self, record: Any) -> Node:
        properties = self._python_properties(
            self._record_field(record, "properties") or {}
        )
        polarity = (
            self._record_field(record, "polarity")
            or properties.get("polarity")
            or "neutral"
        )
        if polarity not in {"positive", "negative", "neutral"}:
            polarity = "neutral"
        kwargs: dict[str, Any] = {
            "uuid": str(
                self._record_field(record, "uuid") or properties.get("uuid") or ""
            ),
            "name": str(
                self._record_field(record, "name") or properties.get("name") or ""
            ),
            "labels": list(self._record_field(record, "labels") or []),
            "description": self._record_field(record, "description") or "",
            "properties": properties,
            "polarity": polarity,
        }
        observations = self._decode_observations(
            self._record_field(record, "observations")
        )
        if observations is None and "observations" in properties:
            observations = self._decode_observations(properties.get("observations"))
        if observations is not None:
            kwargs["observations"] = observations
        metadata = self._record_field(record, "metadata")
        if metadata not in (None, ""):
            kwargs["metadata"] = self._python_properties(metadata)
        elif properties.get("metadata") not in (None, ""):
            kwargs["metadata"] = self._python_properties(properties.get("metadata"))
        last_updated = self._record_field(record, "last_updated")
        if last_updated not in (None, ""):
            kwargs["last_updated"] = self._python_datetime(last_updated)
        happened_at = self._stored_happened_at(
            self._record_field(record, "happened_at")
        )
        if happened_at is not None:
            kwargs["happened_at"] = happened_at
        return Node(**kwargs)

    def _node_from_stored(self, payload: Any) -> Node:
        return self._node_from_stored_fields(payload)

    def find_nodes_by_ckey(self, ckeys: list[str], brain_id: str) -> list[Node]:
        """Resolve only exact keys. Expose a label to the planner for range seeks."""
        if not ckeys:
            return []
        self.ensure_database(brain_id)
        labels = self._node_labels(brain_id)
        match = "MATCH (n) WHERE n.ckey IN $keys"
        # Avoid unbounded UNION plans or skipping unrelated legacy label formats.
        if labels and len(labels) <= 32:
            try:
                branches = [
                    "MATCH (n:"
                    + quote_identifier(label, kind="label")
                    + ") WHERE n.ckey IN $keys RETURN n"
                    for label in sorted(set(labels))
                ]
            except InvalidCypherIdentifier:
                pass
            else:
                match = "CALL { " + " UNION ".join(branches) + " }"
        return self._batch_candidates(match, ckeys, brain_id)

    def find_nodes_by_alias(self, aliases_norm: list[str], brain_id: str) -> list[Node]:
        if not aliases_norm:
            return []
        self.ensure_database(brain_id)
        return self._batch_candidates(
            "MATCH (n) WHERE any(a IN n.aliases_norm WHERE a IN $keys)",
            aliases_norm,
            brain_id,
        )

    def _batch_candidates(
        self, match: str, keys: list[str], brain_id: str
    ) -> list[Node]:
        nodes = {}
        for part in batch.chunks(sorted(set(keys))):
            result = self._run_query(
                match + " RETURN n.uuid AS uuid, labels(n) AS labels, "
                "n.description AS description, properties(n) AS properties, "
                "n.happened_at AS happened_at, n.last_updated AS last_updated, "
                "elementId(n) AS element LIMIT $max_rows",
                brain_id,
                {"keys": part, "max_rows": batch.MAX_ROWS + 1},
                ensure=False,
            )
            if len(result.records) > batch.MAX_ROWS:
                raise ValueError(
                    "Ambiguous batch lookup: too many canonical candidates"
                )
            for record in result.records:
                node = self._node_from_stored_fields(record)
                element = record["element"]
                if not node.uuid or (
                    node.uuid in nodes and nodes[node.uuid][0] != element
                ):
                    raise ValueError("Ambiguous canonical node UUID")
                nodes[node.uuid] = element, node
        return [nodes[key][1] for key in sorted(nodes)]

    def _write_batch_rows(self, query: str, brain_id: str, rows: list[dict]) -> None:
        expected = [row["uuid"] for row in rows]

        def check_rows(result):
            # Runs inside execute_query's managed transaction. A missing endpoint
            # or ambiguous pre-existing UUID rolls back the entire statement.
            if sorted(record["uuid"] for record in result) != expected:
                raise ValueError(
                    "Batch write found missing or ambiguous graph identities"
                )

        self._execute_query_with_retry(
            query,
            brain_id,
            parameters={"rows": rows},
            retry_transient=True,
            result_transformer=check_rows,
        )

    def add_nodes_batch(
        self,
        nodes: list[Node],
        brain_id: str,
        identification_params: dict | None = None,
        metadata: dict | None = None,
    ) -> list[Node]:
        """Replay one resolved unit. The caller holds its brain identity lease."""
        from src.core.saving.identity import merge_source_chunk_ids
        from src.core.verification.facts import is_reserved_verification_key

        rows = []
        for node in nodes:
            labels = tuple(sorted(set(self._clean_labels(node.labels))))
            props = {}
            for key, value in {
                **node.properties,
                **(identification_params or {}),
            }.items():
                key = self._clean_property_key(key)
                if (
                    key != "uuid"
                    and not is_reserved_verification_key(key)
                    and value is not None
                ):
                    props[key] = self._bind_property_value(value)
            props.update(original_type_properties(node.labels))
            props.update(name=node.name, name_key=normalize_value(node.name))
            combined = {**(metadata or {}), **(node.metadata or {})}
            if combined:
                props["metadata"] = self._bind_property_value(combined)
            for attr in ("happened_at", "last_updated", "observations", "polarity"):
                value = getattr(node, attr)
                if value is not None:
                    props[attr] = self._bind_property_value(value)
            props.pop("description", None)
            row = {
                "uuid": node.uuid,
                "description": node.description,
                "props": props,
                "source_chunk_ids": batch.split_provenance(props),
            }
            for key in ("aliases", "aliases_norm", "ingest_task_ids"):
                row[key] = merge_source_chunk_ids(props.pop(key, None))
            rows.append((labels, row))

        if rows:
            self.ensure_database(brain_id)
            for labels, part in batch.grouped_rows(rows):
                self._write_batch_rows(batch.node_query(labels), brain_id, part)
                for label in labels:
                    self._note_written_node_label(brain_id, label)
            self._ensure_conflict_key_indexes(brain_id, pending_only=True)
        return nodes

    def add_relationships_batch(
        self,
        relationships: list[tuple[Node, Predicate, Node]],
        brain_id: str,
    ) -> str:
        """Replay one unit's edges with atomic, replay-safe provenance union."""
        rows = []
        for subject, predicate, target in relationships:
            if not subject.uuid or not target.uuid:
                raise ValueError("Batch relationship endpoints require UUIDs")
            rel_type = clean_label(predicate.name)
            props = self._relationship_property_primitives(predicate.properties)
            for key in ("uuid", "weight", "corroboration"):
                props.pop(key, None)
            props.update(
                description=predicate.description,
                pred_key=normalize_predicate(predicate.name),
            )
            for attr in ("flow_key", "last_updated", "amount"):
                value = getattr(predicate, attr)
                if value is not None:
                    props[attr] = self._neo4j_property_value(value)
            rows.append(
                (
                    (rel_type,),
                    {
                        "uuid": predicate.uuid,
                        "subject_uuid": subject.uuid,
                        "object_uuid": target.uuid,
                        "props": props,
                        "source_chunk_ids": batch.split_provenance(props),
                    },
                )
            )

        if rows:
            self.ensure_database(brain_id)
            for (rel_type,), part in batch.grouped_rows(rows):
                self._write_batch_rows(
                    batch.relationship_query(rel_type), brain_id, part
                )
                self._note_written_relationship_type(brain_id, rel_type)
                self._note_written_conflict_rel_type(brain_id, rel_type)
                self._ensure_uuid_index_for_rel_type(brain_id, rel_type)
            self._ensure_validity_indexes(brain_id, pending_only=True)
            self._ensure_conflict_key_indexes(brain_id, pending_only=True)
        return "ok"

    def add_nodes(
        self,
        nodes: list[Node],
        brain_id: str,
        identification_params: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> list[Node] | str:
        """
        Insert multiple nodes into the specified brain's graph and return representations of the created nodes.

        Ensures the target database exists, merges or creates each node by its identification properties (at minimum the node's name), sets node properties and standard attributes (description, happened_at, last_updated, metadata, observations, polarity, and uuid), and retries on transient database-not-found errors.

        Parameters:
            identification_params (dict, optional): Additional property keys and values used to identify (MERGE) nodes besides name; keys will be normalized to property-style keys.
            metadata (dict, optional): Metadata to attach to each node; this metadata is merged with any existing node.metadata for the returned Node objects.

        Returns:
            list[Node]: A list of Node objects representing the added nodes. Each returned Node preserves the original node fields and has its metadata set to the merge of the node's own metadata and the provided `metadata`.
        """
        from src.core.verification.facts import is_reserved_verification_key

        results = []
        added_nodes: list[Node] = []
        last_invalid: InvalidCypherIdentifier | None = None
        self.ensure_database(brain_id)

        for node in nodes:
            if not node.uuid:
                raise ValueError("Node uuid is required for upsert")

            try:
                clean_label_names = [clean_label(label) for label in node.labels]
                if not clean_label_names:
                    raise InvalidCypherIdentifier(
                        "At least one label is required",
                        kind="label",
                        value=node.labels,
                    )
            except InvalidCypherIdentifier as exc:
                print(
                    f"[!] Skipping node {node.uuid} with invalid labels {node.labels}: {exc}"
                )
                last_invalid = exc
                continue

            merged_metadata = {**(metadata or {}), **(node.metadata or {})}
            merged_metadata.pop("_created_this_write", None)
            all_properties = {
                **(node.properties or {}),
                **original_type_properties(node.labels),
                "metadata": merged_metadata or None,
                "name": node.name,
                "name_key": normalize_value(node.name),
            }

            identification_keys: set[str] = set()
            if identification_params:
                for key, value in identification_params.items():
                    normalized_key = self._clean_property_key(key)
                    if normalized_key not in {"uuid", "name", "name_key"}:
                        all_properties[normalized_key] = value
                        identification_keys.add(normalized_key)
            all_properties["name_key"] = normalize_value(node.name)

            attributes = [
                "description",
                "happened_at",
                "last_updated",
                "metadata",
                "observations",
                "polarity",
            ]

            for attr in attributes:
                if attr == "metadata":
                    continue
                if getattr(node, attr, None) is not None:
                    all_properties[attr] = getattr(node, attr)

            regular_props: dict[str, Any] = {}
            description_value = None
            list_props: dict[str, Any] = {}
            for key, value in all_properties.items():
                cleaned_key = (
                    key if key in identification_keys else self._clean_property_key(key)
                )
                if key == "description":
                    description_value = value
                elif key in {"source_chunk_ids", "aliases", "ingest_task_ids"}:
                    list_props[static_property_key(key)] = self._bind_property_value(
                        value
                    )
                elif (
                    cleaned_key == "uuid"
                    or cleaned_key in {"_ingest_created", "_created_this_write"}
                    or is_reserved_verification_key(key)
                    or is_reserved_verification_key(cleaned_key)
                ):
                    continue
                else:
                    regular_props[cleaned_key] = self._bind_property_value(value)

            regular_props.pop("_ingest_created", None)
            regular_props.pop("_created_this_write", None)
            params: dict[str, Any] = {"uuid": node.uuid, "props": regular_props}
            assignments = ["n += $props"]
            if description_value is not None:
                params["description"] = description_value
                desc = static_property_key("description")
                assignments.append(
                    "n." + desc + " = CASE "
                    "WHEN n." + desc + " IS NULL OR n." + desc + " = '' THEN $description "
                    "WHEN $description IS NULL OR $description = '' THEN n." + desc + " "
                    "WHEN toLower(n." + desc + ") CONTAINS toLower($description) THEN n." + desc + " "
                    "WHEN toLower($description) CONTAINS toLower(n." + desc + ") THEN $description "
                    "ELSE n." + desc + " + ' | ' + $description END"
                )
            for list_key, list_value in list_props.items():
                params[list_key] = list_value
                assignments.append(
                    "n." + list_key + " = CASE "
                    "WHEN n." + list_key + " IS NULL THEN $" + list_key + " "
                    "WHEN $" + list_key + " IS NULL THEN n." + list_key + " "
                    "ELSE n." + list_key + " + [x IN $" + list_key + " WHERE NOT x IN n." + list_key + "] END"
                )

            labels_expression = self._quoted_labels(node.labels)
            batch = getattr(self, "_write_batch", None)
            if batch is not None and getattr(batch, "active", False):
                if getattr(batch, "nodes", None) is None:
                    batch.nodes = []
                batch.nodes.append({
                    "uuid": node.uuid,
                    "name": node.name,
                    "labels": clean_label_names,
                    "labels_expression": labels_expression,
                    "props": regular_props,
                    "description": description_value,
                    "list_props": list_props,
                })
                for label in clean_label_names:
                    self._note_written_node_label(brain_id, label)
                added_nodes.append(
                    Node(
                        uuid=node.uuid,
                        labels=node.labels,
                        name=node.name,
                        description=node.description,
                        properties={
                            **(node.properties or {}),
                            **original_type_properties(node.labels),
                        },
                        metadata={**(node.metadata or {}), **(metadata or {})},
                    )
                )
                continue
            cypher_query = (
                "MERGE (n:" + labels_expression + " {uuid: $uuid})\n"
                "ON CREATE SET n._ingest_created = true\n"
                "SET " + ", ".join(assignments) + "\n"
                "WITH n, n._ingest_created AS created\n"
                "REMOVE n._ingest_created\n"
                "RETURN n, coalesce(created, false) AS created"
            )
            try:
                result = self._run_query(
                    cypher_query, brain_id, params, retry=True, ensure=False
                )
                results.append(result)
                for label in clean_label_names:
                    self._note_written_node_label(brain_id, label)
            except Exception as e:
                print(f"Error adding node: {e} - {cypher_query}")
                raise
            stored_properties = {
                **(node.properties or {}),
                **original_type_properties(node.labels),
            }
            returned_metadata = {
                k: v
                for k, v in {**(node.metadata or {}), **(metadata or {})}.items()
                if k != "_created_this_write"
            }
            returned_metadata["_created_this_write"] = _created_flag_from_result(result)
            added_nodes.append(
                Node(
                    uuid=node.uuid,
                    labels=node.labels,
                    name=node.name,
                    description=node.description,
                    properties=stored_properties,
                    metadata=returned_metadata,
                )
            )

        if added_nodes:
            self._ensure_conflict_key_indexes(brain_id, pending_only=True)
        if not added_nodes and last_invalid is not None:
            raise last_invalid
        return added_nodes

    _REL_UNWIND_CHUNK = 500
    _NODE_UNWIND_CHUNK = 500

    def batch_writes(self, brain_id: str):
        @contextmanager
        def _batch():
            if getattr(self, "_write_batch", None) is None:
                self._write_batch = threading.local()
            batch = self._write_batch
            if getattr(batch, "active", False):
                yield
                return
            batch.active = True
            batch.brain_id = brain_id
            batch.nodes = []
            batch.groups = {}
            try:
                yield
                self._flush_node_batch()
                self._flush_rel_batch()
            finally:
                batch.active = False
                batch.nodes = None
                batch.groups = None
                batch.brain_id = None

        return _batch()

    def _flush_node_batch(self) -> int:
        batch = getattr(self, "_write_batch", None)
        rows = getattr(batch, "nodes", None) if batch is not None else None
        brain_id = getattr(batch, "brain_id", None) if batch is not None else None
        if not rows or not brain_id:
            return 0
        self.ensure_database(brain_id)
        chunk = max(1, int(self._NODE_UNWIND_CHUNK))
        written = 0
        grouped = {}
        for row in rows:
            grouped.setdefault(row["labels_expression"], []).append(row)
        desc = static_property_key("description")
        for labels_expression, group in grouped.items():
            query = (
                "UNWIND $rows AS row\n"
                "MERGE (n:" + labels_expression + " {uuid: row.uuid})\n"
                "SET n += row.props\n"
                "SET n." + desc + " = CASE "
                "WHEN n." + desc + " IS NULL OR n." + desc + " = '' THEN row.description "
                "WHEN row.description IS NULL OR row.description = '' THEN n." + desc + " "
                "WHEN toLower(n." + desc + ") CONTAINS toLower(row.description) THEN n." + desc + " "
                "WHEN toLower(row.description) CONTAINS toLower(n." + desc + ") THEN row.description "
                "ELSE n." + desc + " + ' | ' + row.description END\n"
                "RETURN n"
            )
            for offset in range(0, len(group), chunk):
                slice_rows = group[offset : offset + chunk]
                self._run_query(
                    query, brain_id, {"rows": slice_rows}, retry=True, ensure=False
                )
                written += len(slice_rows)
        return written

    def _flush_rel_batch(self) -> int:
        batch = getattr(self, "_write_batch", None)
        groups = getattr(batch, "groups", None) if batch is not None else None
        brain_id = getattr(batch, "brain_id", None) if batch is not None else None
        if not groups or not brain_id:
            return 0
        self.ensure_database(brain_id)
        chunk = max(1, int(self._REL_UNWIND_CHUNK))
        written = 0
        for rel_type, rows in groups.items():
            query = (
                "UNWIND $rows AS row\n"
                "MATCH (a) WHERE a['uuid'] = row.subject_uuid\n"
                "MATCH (b) WHERE b['uuid'] = row.object_uuid\n"
                "MERGE (a)-[r:" + rel_type + " {uuid: row.predicate_uuid}]->(b)\n"
                "SET r['description'] = row.description,\n"
                "    r['v_id'] = row.v_id,\n"
                "    r['flow_key'] = row.flow_key,\n"
                "    r['pred_key'] = row.pred_key\n"
                "SET r += row.extra_props"
            )
            for offset in range(0, len(rows), chunk):
                slice_rows = rows[offset : offset + chunk]
                self._run_query(
                    query, brain_id, {"rows": slice_rows}, retry=True, ensure=False
                )
                written += len(slice_rows)
        return written

    def add_relationship(
        self,
        subject: Node,
        predicate: Predicate,
        to_object: Node,
        brain_id: str,
    ) -> str:
        """
        Create or update a relationship of the given predicate type between two existing nodes and set relationship attributes.

        Matches the source node by its labels and name (from `subject`) and the target node by its labels and name (from `to_object`), merges a relationship of type `predicate.name` between them, and sets relationship fields (including `uuid`, `description`, `v_id`, and any provided `properties`, `happened_at`, `flow_key`, `last_updated`) from the supplied `predicate`, `subject`, and `to_object` objects. Ensures the target database exists before executing the query.

        Parameters:
                subject (Node): Source node whose labels and `name` are used to find the relationship start.
                predicate (Predicate): Relationship descriptor whose `name` determines the relationship type and whose fields supply relationship attributes to set.
                to_object (Node): Target node whose labels and `name` are used to find the relationship end.
                brain_id (str): Database name to run the query against.

        Returns:
                str: ``ok`` when the relationship was merged.
        """

        objects = [subject, to_object, predicate]
        attributes = [
            "properties",
            "description",
            "happened_at",
            "flow_key",
            "last_updated",
            "amount",
        ]

        if not subject.uuid or not to_object.uuid or not predicate.uuid:
            raise ValueError("Subject, object, and predicate uuids are required for upsert")

        extra_props: dict[str, Any] = {}
        for obj in objects:
            for attr in attributes:
                value = getattr(obj, attr, None)
                if value is None or value == "":
                    continue
                if attr == "properties":
                    continue
                extra_props[static_property_key(attr)] = self._neo4j_property_value(
                    value
                )
        extra_props.update(self._relationship_property_primitives(predicate.properties))
        extra_props.pop("uuid", None)
        extra_props.pop("pred_key", None)
        from src.core.verification.facts import VERIFICATION_PROPERTY_FIELDS

        for key in VERIFICATION_PROPERTY_FIELDS:
            extra_props.pop(key, None)

        rel_type = self._quoted_rel_type(predicate.name)
        params = {
            "subject_uuid": subject.uuid,
            "object_uuid": to_object.uuid,
            "predicate_uuid": predicate.uuid,
            "description": predicate.description,
            "v_id": (predicate.properties or {}).get("v_id"),
            "flow_key": predicate.flow_key,
            "pred_key": normalize_predicate(predicate.name),
            "extra_props": extra_props,
        }
        extra_set = "SET r += $extra_props" if extra_props else ""
        batch = getattr(self, "_write_batch", None)
        if batch is not None and getattr(batch, "active", False):
            groups = getattr(batch, "groups", None)
            if groups is None:
                batch.groups = {}
                groups = batch.groups
            groups.setdefault(rel_type, []).append({
                "subject_uuid": subject.uuid,
                "object_uuid": to_object.uuid,
                "predicate_uuid": predicate.uuid,
                "description": predicate.description,
                "v_id": (predicate.properties or {}).get("v_id"),
                "flow_key": predicate.flow_key,
                "pred_key": normalize_predicate(predicate.name),
                "extra_props": extra_props,
            })
            self._note_written_relationship_type(brain_id, predicate.name)
            self._note_written_conflict_rel_type(brain_id, predicate.name)
            self._ensure_uuid_index_for_rel_type(brain_id, predicate.name)
            return "ok"
        cypher_query = (
            "MATCH (a) WHERE a['uuid'] = $subject_uuid\n"
            "MATCH (b) WHERE b['uuid'] = $object_uuid\n"
            "MERGE (a)-[r:" + rel_type + " {uuid: $predicate_uuid}]->(b)\n"
            "SET r['description'] = $description,\n"
            "    r['v_id'] = $v_id,\n"
            "    r['flow_key'] = $flow_key,\n"
            "    r['pred_key'] = $pred_key\n"
            + extra_set
            + "\nRETURN a, b, r"
        )

        result = self._run_query(cypher_query, brain_id, params)
        if not getattr(result, "records", None):
            raise ValueError("Relationship endpoints were not found")
        self._note_written_relationship_type(brain_id, predicate.name)
        self._note_written_conflict_rel_type(brain_id, predicate.name)
        self._ensure_uuid_index_for_rel_type(brain_id, predicate.name)
        self._ensure_validity_indexes(brain_id, pending_only=True)
        self._ensure_conflict_key_indexes(brain_id, pending_only=True)
        return "ok"

    def search_graph(self, nodes: list[Node], brain_id: str) -> list[Node]:
        """
        Search the graph for nodes and 1 degree relationships.
        """
        if not nodes:
            return []

        payload = [
            {"name": node.name, "labels": self._clean_labels(node.labels)}
            for node in nodes
        ]
        cypher_query = (
            "UNWIND $nodes AS node\n"
            "MATCH (n)\n"
            "WHERE n['name'] = node.name AND all(l IN node.labels WHERE l IN labels(n))\n"
            "OPTIONAL MATCH (n)-[r*1]-(m)\n"
            "RETURN n, r, m"
        )
        result = self._run_query(cypher_query, brain_id, {"nodes": payload})
        return result

    def node_text_search(self, text: str, brain_id: str) -> list[Node]:
        """
        Search the graph for nodes by partial text match into the name of the nodes.
        """
        cypher_query = (
            "MATCH (n)\n"
            "WHERE toLower(n['name']) CONTAINS toLower($text)\n"
            "RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, "
            "n['description'] as description,\n"
            "properties(n) as properties,\n"
            "n['polarity'] as polarity, n['happened_at'] as happened_at, "
            "n['last_updated'] as last_updated,\n"
            "n['observations'] as observations, n['metadata'] as metadata"
        )
        result = self._run_query(cypher_query, brain_id, {"text": text})
        return [self._node_from_stored_fields(record) for record in result.records]

    def get_nodes_by_uuid(
        self,
        uuids: list[str],
        brain_id: str,
        with_relationships: Optional[bool] = False,
        relationships_depth: Optional[int] = 1,
        relationships_type: Optional[list[str]] = None,
        preferred_labels: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Get nodes by their UUIDs with optional relationships.
        """
        params: dict[str, Any] = {"uuids": list(uuids)}
        cypher_query = "MATCH (n) WHERE n['uuid'] IN $uuids\n"

        if with_relationships:
            depth = require_path_depth(relationships_depth or 1, name="relationships_depth")
            if relationships_type and len(relationships_type) > 0:
                rel_pattern = quote_rel_types_pattern(relationships_type)
                cypher_query += (
                    "OPTIONAL MATCH (n)-[r:"
                    + rel_pattern
                    + "*1.."
                    + str(depth)
                    + "]-(m)\n"
                )
            else:
                cypher_query += (
                    "OPTIONAL MATCH (n)-[r*1.." + str(depth) + "]-(m)\n"
                )
            if preferred_labels and len(preferred_labels) > 0:
                params["preferred_labels"] = self._clean_labels(preferred_labels)
                cypher_query += (
                    "WHERE any(lbl IN labels(m) WHERE lbl IN $preferred_labels)\n"
                )
            cypher_query += (
                "WITH n, r, m\n"
                "WHERE r IS NOT NULL OR m IS NOT NULL\n"
            )

        cypher_query += (
            "RETURN\n"
            "    n['uuid'] as uuid, n['name'] as name, labels(n) as labels, "
            "n['description'] as description, properties(n) as properties"
        )

        if with_relationships:
            cypher_query += (
                ", r, m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, "
                "m['description'] as m_description, properties(m) as m_properties"
            )

        result = self._run_query(cypher_query, brain_id, params)

        if with_relationships:
            return [
                {
                    "node": Node(
                        uuid=record["uuid"],
                        name=record["name"],
                        labels=record["labels"],
                        description=record["description"],
                        properties=self._python_properties(record["properties"]),
                    ),
                    "relationships": record["r"] if record["r"] else None,
                    "related_nodes": (
                        Node(
                            uuid=record["m_uuid"],
                            name=record["m_name"],
                            labels=record["m_labels"],
                            description=record["m_description"],
                            properties=self._python_properties(record["m_properties"]),
                        )
                        if record["m_uuid"]
                        else None
                    ),
                }
                for record in result.records
            ]
        else:
            return [
                Node(
                    uuid=record["uuid"],
                    name=record["name"],
                    labels=record["labels"],
                    description=record["description"],
                    properties=self._python_properties(record["properties"]),
                )
                for record in result.records
            ]

    def get_graph_entities(self, brain_id: str) -> list[str]:
        """
        Get the entities of the graph.
        """
        cypher_query = """
        MATCH (n)
        RETURN DISTINCT labels(n) as labels
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [label for record in result.records for label in record["labels"]]

    def get_graph_relationships(self, brain_id: str) -> list[str]:
        """
        Get the relationships of the graph.
        """
        cypher_query = """
        CALL db.relationshipTypes() YIELD relationshipType
        RETURN relationshipType
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["relationshipType"] for record in result.records]

    def get_by_uuid(self, uuid: str, brain_id: str) -> Node:
        """
        Retrieve a node by its UUID.

        Deprecated: use `get_by_uuids` which returns richer node data and supports batching.

        Parameters:
            uuid (str): The UUID of the node to retrieve.
            brain_id (str): Target database/brain identifier.

        Returns:
            Node or None: The matching node, or `None` if no node with the given UUID exists.
        """
        cypher_query = """
        MATCH (n) WHERE n['uuid'] = $uuid
        RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, n['description'] as description,
        properties(n) as properties,
        n['polarity'] as polarity, n['happened_at'] as happened_at, n['last_updated'] as last_updated,
        n['observations'] as observations, n['metadata'] as metadata
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query, parameters_={"uuid": uuid}, database_=brain_id
        )
        if not result.records or len(result.records) == 0:
            return None
        return self._node_from_stored_fields(result.records[0])

    def get_by_uuids(self, uuids: list[str], brain_id: str) -> list[Node]:
        """
        Retrieve nodes that match the given UUIDs from the specified database.

        Parameters:
            uuids (list[str]): Node UUIDs to fetch.
            brain_id (str): Name of the Neo4j database to query.

        Returns:
            list[Node]: Nodes with identifiers, names, labels, descriptions, and properties; includes, when available, polarity, happened_at, last_updated, observations, and metadata.
        """
        cypher_query = (
            "MATCH (n) WHERE n['uuid'] IN $uuids\n"
            "RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, "
            "n['description'] as description,\n"
            "properties(n) as properties,\n"
            "n['polarity'] as polarity, n['happened_at'] as happened_at, "
            "n['last_updated'] as last_updated,\n"
            "n['observations'] as observations, n['metadata'] as metadata"
        )
        result = self._run_query(cypher_query, brain_id, {"uuids": list(uuids)})
        return [self._node_from_stored_fields(record) for record in result.records]

    def get_by_identification_params(
        self,
        identification_params: IdentificationParams,
        brain_id: str,
        entity_types: Optional[list[str]] = None,
    ) -> Node:
        """
        Finds a node matching the provided identification parameters and optional entity types.

        Parameters:
            identification_params (IdentificationParams): Identification fields used to locate the node (model_dump is used to build WHERE clauses).
            brain_id (str): Target database identifier to query.
            entity_types (list[str], optional): Node labels to restrict the match; when provided, the search matches nodes with any of these labels.

        Returns:
            Node or None: The matching Node populated with uuid, name, labels, description, and properties, or `None` if no node is found.
        """

        params_dict = identification_params.model_dump(
            mode="json", exclude={"entity_types"}
        )

        where_clauses = []
        query_params: dict[str, Any] = {}

        for idx, (key, value) in enumerate(params_dict.items()):
            key_name = "key_" + str(idx)
            value_name = "param_" + str(idx)
            where_clauses.append("n[$" + key_name + "] = $" + value_name)
            query_params[key_name] = self._clean_property_key(key)
            query_params[value_name] = self._bind_property_value(value)

        if entity_types:
            query_params["entity_types"] = self._clean_labels(entity_types)
            where_clauses.append(
                "ANY(lbl IN labels(n) WHERE lbl IN $entity_types)"
            )
        where_str = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

        cypher_query = (
            "MATCH (n) " + where_str + "\n"
            "RETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, "
            "n['description'] as description,\n"
            "properties(n) as properties,\n"
            "n['polarity'] as polarity, n['happened_at'] as happened_at, "
            "n['last_updated'] as last_updated,\n"
            "n['observations'] as observations, n['metadata'] as metadata"
        )

        result = self._run_query(cypher_query, brain_id, query_params)
        if not result.records or len(result.records) == 0:
            return None
        return self._node_from_stored_fields(result.records[0])

    def get_neighbors(
        self,
        nodes: list[Node | str],
        brain_id: str,
        same_type_only: bool = False,
        limit: int | None = None,
        of_types: Optional[list[str]] = None,
    ) -> Dict[str, List[Tuple[Predicate, Node]]]:
        """
        Retrieve neighboring nodes connected to each given node, grouped by source node UUID.

        Parameters:
            nodes (list[Node | str]): List of Node objects or node UUID strings to find neighbors for.
            brain_id (str): Database identifier to query.
            same_type_only (bool): If True, include only neighbors whose labels share at least one label with the source node.
            limit (int | None): Optional maximum number of neighbor records to return (applies to the entire result set).
            of_types (Optional[list[str]]): Optional list of node label names to filter neighbors by those labels.

        Returns:
            Dict[str, List[Tuple[Predicate, Node]]]: Mapping from each source node UUID to a list of tuples (Predicate, Node),
                where Predicate describes the relationship (including direction, properties, flow key, and UUID) between the source
                and the neighbor, and Node represents the neighboring node (including its UUID, name, labels, description, and properties).
        """
        if len(nodes) == 0:
            return {}

        if isinstance(nodes[0], str):
            node_uuids = nodes
        else:
            node_uuids = [node.uuid for node in nodes]

        params: dict[str, Any] = {"uuids": list(node_uuids)}
        cypher_query = (
            "MATCH (n)-[r]-(c)\n"
            "WHERE n['uuid'] IN $uuids\n"
        )

        if same_type_only:
            cypher_query += " AND size([l IN labels(n) WHERE l IN labels(c)]) > 0"

        if of_types:
            params["of_types"] = self._clean_labels(of_types)
            cypher_query += " AND ANY(l IN labels(c) WHERE l IN $of_types)"

        cypher_query += (
            "\nRETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, "
            "n['description'] as description,\n"
            "properties(n) as properties,\n"
            "n['polarity'] as polarity, n['happened_at'] as happened_at, "
            "n['last_updated'] as last_updated,\n"
            "n['observations'] as observations, n['metadata'] as metadata, r AS rel,\n"
            "CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction,\n"
            "type(r) AS rel_type, r['description'] AS rel_description, "
            "properties(r) AS rel_properties, r['flow_key'] as rel_flowkey, "
            "r['uuid'] as rel_uuid,\n"
            "c['uuid'] AS c_uuid, c['name'] AS c_name, labels(c) AS c_labels, "
            "c['description'] AS c_description, properties(c) AS c_properties\n"
        )
        if limit is not None:
            params["limit"] = require_limit(limit)
            cypher_query += " LIMIT $limit"

        result = self._run_query(cypher_query, brain_id, params)

        neighbors_dict: Dict[str, List[Tuple[Predicate, Node]]] = {
            uuid: [] for uuid in node_uuids
        }

        for record in result.records:
            source_uuid = record["uuid"]
            neighbor = (
                Predicate(
                    name=record.get("rel_type", "") or "",
                    description=record.get("rel_description", "") or "",
                    direction=record.get("direction", "neutral"),
                    properties=self._python_properties(record.get("rel_properties", {}) or {}),
                    flow_key=record.get("rel_flowkey", "") or "",
                    uuid=record.get("rel_uuid", "") or "",
                ),
                Node(
                    uuid=record.get("c_uuid", ""),
                    name=record.get("c_name", "") or "",
                    labels=record.get("c_labels", []) or [],
                    description=record.get("c_description", "") or "",
                    properties=self._python_properties(record.get("c_properties", {}) or {}),
                ),
            )
            if source_uuid in neighbors_dict:
                neighbors_dict[source_uuid].append(neighbor)

        return neighbors_dict

    def get_node_with_rel_by_uuid(
        self, rel_ids_with_node_ids: list[tuple[str, str]], brain_id: str
    ) -> list[dict]:
        """
        Get the node with the relationships by their UUIDs.
        """

    def get_neighbor_node_tuples(
        self, a_uuid: str, b_uuids: list[str], brain_id: str
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        Get the neighbor node tuples by their UUIDs.
        """
        cypher_query = (
            "MATCH (n)-[r]-(m)\n"
            "WHERE n['uuid'] = $a_uuid AND m['uuid'] IN $b_uuids\n"
            "RETURN\n"
            "    n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels,\n"
            "    n['description'] as n_description, properties(n) as n_properties,\n"
            "    m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels,\n"
            "    m['description'] as m_description, properties(m) as m_properties, r as rel"
        )
        result = self._run_query(
            cypher_query, brain_id, {"a_uuid": a_uuid, "b_uuids": list(b_uuids)}
        )

        if not result.records:
            if os.getenv("DEBUG") == "true":
                raise ValueError(
                    f"No neighbor nodes found for UUID: {a_uuid} and b_uuids: {b_uuids}"
                )
            else:
                return []

        tuples = []
        for record in result.records:
            rel = record["rel"]

            rel_type = getattr(rel, "type", None) or ""
            rel_desc = ""
            try:
                rel_desc = rel.get("description", "")
            except Exception:
                try:
                    rel_desc = rel["description"]
                except Exception:
                    rel_desc = ""

            direction = "out"
            try:
                start_node = rel.nodes[0]
                start_uuid = None
                try:
                    start_uuid = start_node.get("uuid", None)
                except Exception:
                    start_uuid = start_node["uuid"]
                if start_uuid != record["n_uuid"]:
                    direction = "in"
            except Exception:
                direction = "out"

            tuples.append(
                (
                    Node(
                        uuid=record.get("n_uuid", ""),
                        name=record.get("n_name", "") or "",
                        labels=record.get("n_labels", []) or [],
                        description=record.get("n_description", "") or "",
                        properties=self._python_properties(record.get("n_properties", {}) or {}),
                    ),
                    Predicate(
                        name=rel_type,
                        description=rel_desc,
                        direction=direction,
                    ),
                    Node(
                        uuid=record.get("m_uuid", ""),
                        name=record.get("m_name", "") or "",
                        labels=record.get("m_labels", []) or [],
                        description=record.get("m_description", "") or "",
                        properties=self._python_properties(record.get("m_properties", {}) or {}),
                    ),
                )
            )

        return tuples

    def get_connected_nodes(
        self,
        brain_id: str,
        node: Optional[Node] = None,
        uuids: Optional[list[str]] = None,
        limit: Optional[int] = 10,
        with_labels: Optional[list[str]] = None,
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        Get the connected nodes by their UUIDs.
        """
        params: dict[str, Any] = {}
        clauses = []
        if node:
            params["node_uuid"] = node.uuid
            clauses.append("n['uuid'] = $node_uuid")
        elif uuids:
            params["uuids"] = list(uuids)
            clauses.append("n['uuid'] IN $uuids")
        if with_labels:
            params["with_labels"] = list(with_labels)
            clauses.append("ANY(l IN labels(m) WHERE l IN $with_labels)")
        where_str = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        cypher_query = (
            "MATCH (n)-[r]-(m)\n"
            + where_str
            + "\nRETURN\n"
            "    m['uuid'] as uuid, m['name'] as name, labels(m) as labels, "
            "m['description'] as description, properties(m) as properties,\n"
            "    r as rel, type(r) as rel_type, r['description'] as rel_description,\n"
            "    n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, "
            "n['description'] as n_description, properties(n) as n_properties,\n"
            "    CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction"
        )
        result = self._run_query(cypher_query, brain_id, params)
        return [
            (
                Node(
                    uuid=record.get("uuid", ""),
                    name=record.get("name", "") or "",
                    labels=record.get("labels", []) or [],
                    description=record.get("description", "") or "",
                    properties=self._python_properties(record.get("properties", {}) or {}),
                ),
                Predicate(
                    name=record.get("rel_type", "") or "",
                    description=record.get("rel_description", "") or "",
                    direction=record.get("direction", "neutral"),
                ),
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=self._python_properties(record.get("n_properties", {}) or {}),
                ),
            )
            for record in result.records
        ]

    def search_relationships(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        relationship_types: Optional[list[str]] = None,
        from_node_labels: Optional[list[str]] = None,
        to_node_labels: Optional[list[str]] = None,
        relationship_uuids: Optional[list[str]] = None,
        query_text: Optional[str] = None,
        query_search_target: Optional[str] = "all",
    ) -> SearchRelationshipsResult:
        """
        Search the relationships of the graph.
        """
        filters = []
        params: dict[str, Any] = {
            "skip": require_limit(skip, name="skip"),
            "limit": require_limit(limit),
        }
        if relationship_types:
            params["relationship_types"] = list(relationship_types)
            filters.append("type(r) IN $relationship_types")
        if from_node_labels:
            params["from_node_labels"] = self._clean_labels(from_node_labels)
            filters.append("ANY(lbl IN labels(n) WHERE lbl IN $from_node_labels)")
        if to_node_labels:
            params["to_node_labels"] = self._clean_labels(to_node_labels)
            filters.append("ANY(lbl IN labels(m) WHERE lbl IN $to_node_labels)")
        if relationship_uuids:
            params["relationship_uuids"] = list(relationship_uuids)
            filters.append("r['uuid'] IN $relationship_uuids")
        if query_text:
            params["query_text"] = query_text
            if query_search_target == "all":
                filters.append(
                    "(toLower(coalesce(n['name'], n['name'], '')) CONTAINS toLower($query_text) OR "
                    "toLower(coalesce(m['name'], m['name'], '')) CONTAINS toLower($query_text) OR "
                    "toLower(coalesce(r['description'], r['description'], '')) CONTAINS toLower($query_text))"
                )
            elif query_search_target == "node_name":
                filters.append("toLower(n['name']) CONTAINS toLower($query_text)")
            elif query_search_target == "relationship_description":
                filters.append("toLower(r['description']) CONTAINS toLower($query_text)")
            elif query_search_target == "relationship_name":
                filters.append("toLower(r['name']) CONTAINS toLower($query_text)")
        where_str = ("WHERE " + " AND ".join(filters)) if filters else ""
        return_clause = (
            "RETURN n['uuid'] AS n_uuid, n['name'] AS n_name, labels(n) AS n_labels,\n"
            "    n['description'] AS n_description, properties(n) AS n_properties,\n"
            "    r AS rel, type(r) AS rel_type, r['description'] AS rel_description,\n"
            "    m['uuid'] AS m_uuid, m['name'] AS m_name, labels(m) AS m_labels,\n"
            "    m['description'] AS m_description, properties(m) AS m_properties\n"
            "SKIP $skip\n"
            "LIMIT $limit"
        )
        cypher_query = "MATCH (n)-[r]->(m)\n" + where_str + "\n" + return_clause
        cypher_count = (
            "MATCH (n)-[r]->(m)\n" + where_str + "\nRETURN count(r) AS total"
        )
        result = self._run_query(cypher_query, brain_id, params)
        count_result = self._run_query(cypher_count, brain_id, params, ensure=False)
        total = 0
        if count_result and count_result.records:
            total = count_result.records[0].get("total") or 0

        triples: list[Triple] = []
        for record in result.records:
            relationship = record.get("rel")
            if relationship is None:
                continue
            subject_properties = self._python_properties(record.get("n_properties"))
            object_properties = self._python_properties(record.get("m_properties"))
            relationship_properties = self._python_properties(relationship)
            subject_uuid = record.get("n_uuid") or subject_properties.get("uuid")
            object_uuid = record.get("m_uuid") or object_properties.get("uuid")
            subject_name = (
                record.get("n_name")
                or subject_properties.get("name")
                or subject_properties.get("Name")
                or subject_uuid
            )
            object_name = (
                record.get("m_name")
                or object_properties.get("name")
                or object_properties.get("Name")
                or object_uuid
            )
            subject_description = (
                record.get("n_description")
                or subject_properties.get("description")
                or subject_properties.get("Description")
            )
            object_description = (
                record.get("m_description")
                or object_properties.get("description")
                or object_properties.get("Description")
            )
            subject_labels = (
                record.get("n_labels") or subject_properties.get("labels") or []
            )
            object_labels = (
                record.get("m_labels") or object_properties.get("labels") or []
            )
            relationship_type = record.get("rel_type") or relationship.type
            relationship_description = (
                record.get("rel_description")
                or relationship_properties.get("description")
                or relationship_properties.get("Description")
            )
            subject_uuid_value = subject_uuid or str(relationship.start_node.element_id)
            object_uuid_value = object_uuid or str(relationship.end_node.element_id)
            subject_name_value = subject_name or subject_uuid_value
            object_name_value = object_name or object_uuid_value
            start_uuid = (
                relationship.start_node.get("uuid")
                if "uuid" in relationship.start_node
                else str(relationship.start_node.element_id)
            )
            direction = "out"
            if str(subject_uuid_value) != str(start_uuid):
                direction = "in"
            triples.append(
                Triple(
                    subject=Node(
                        uuid=str(subject_uuid_value),
                        name=str(subject_name_value),
                        labels=list(subject_labels),
                        description=subject_description,
                        properties=subject_properties,
                    ),
                    predicate=Predicate(
                        uuid=str(relationship_properties.get("uuid") or ""),
                        name=str(relationship_type),
                        description=relationship_description or "",
                        direction=direction,
                        properties=relationship_properties,
                        observations=None,
                        level=None,
                        deprecated=relationship_properties.get("deprecated", False),
                    ),
                    object=Node(
                        uuid=str(object_uuid_value),
                        name=str(object_name_value),
                        labels=list(object_labels),
                        description=object_description,
                        properties=object_properties,
                    ),
                )
            )
        return SearchRelationshipsResult(results=triples, total=total)

    def _conflict_scan_match_blocks(
        self,
        *,
        node_preds: list[str],
        object_pred: str,
        rel_filters: list[str],
        cursor_uuid_pred: str,
    ) -> tuple[str, str]:
        rel_where_parts = list(rel_filters)
        if cursor_uuid_pred:
            rel_where_parts.append(cursor_uuid_pred)
        rel_where = (
            (" WHERE " + " AND ".join(rel_where_parts)) if rel_where_parts else ""
        )
        count_rel_where = (
            (" WHERE " + " AND ".join(rel_filters)) if rel_filters else ""
        )
        if not node_preds and not object_pred:
            match_block = "MATCH (n)-[r]->(m)" + rel_where + "\n"
            count_block = "MATCH (n)-[r]->(m)" + count_rel_where + "\n"
            return match_block, count_block

        def _expand(rel_clause: str, start: str) -> str:
            return start + "\nMATCH (n)-[r]->(m)" + rel_clause

        list_branches: list[str] = []
        count_branches: list[str] = []
        if node_preds:
            node_where = "MATCH (n) WHERE " + " OR ".join(node_preds)
            if cursor_uuid_pred:
                node_where += " AND " + cursor_uuid_pred
            list_branches.append(_expand(rel_where, node_where))
            count_branches.append(
                _expand(count_rel_where, "MATCH (n) WHERE " + " OR ".join(node_preds))
            )
        if object_pred:
            object_where = "MATCH (m) WHERE " + object_pred
            list_branches.append(_expand(rel_where, object_where))
            count_branches.append(_expand(count_rel_where, object_where))

        def _join(branches: list[str]) -> str:
            if len(branches) == 1:
                return branches[0] + "\n"
            inner = "\nUNION\n".join(
                branch + "\nRETURN n, r, m" for branch in branches
            )
            return "CALL {\n" + inner + "\n}\n"

        return _join(list_branches), _join(count_branches)

    def list_validity_relationships(
        self,
        brain_id: str,
        skip: int = 0,
        limit: int = 100,
        since: str | None = None,
        until: str | None = None,
        subject_uuids: list[str] | None = None,
        relationship_uuids: list[str] | None = None,
        after_subject_uuid: str | None = None,
        after_predicate: str | None = None,
        after_relationship_uuid: str | None = None,
        object_uuids: list[str] | None = None,
        subject_names: list[str] | None = None,
    ) -> tuple[list[tuple[Node, Predicate, Node]], int]:
        params: dict[str, Any] = {
            "skip": require_int(skip, name="skip", minimum=0, maximum=10_000_000),
            "limit": require_limit(limit),
        }
        rel_filters: list[str] = []
        if since and until:
            rel_filters.append(relationship_changed_in_window_clause("r"))
            params["since"] = since
            params["until"] = until
        if relationship_uuids:
            params["relationship_uuids"] = list(relationship_uuids)
            rel_filters.append("r['uuid'] IN $relationship_uuids")
        node_preds: list[str] = []
        if subject_uuids:
            params["subject_uuids"] = list(subject_uuids)
            node_preds.append("n['uuid'] IN $subject_uuids")
        names: list[str] = []
        if subject_names:
            for name in subject_names:
                normalized = normalize_value(name)
                if normalized:
                    names.append(normalized)
            if names:
                params["subject_names"] = names
                params["name_whitespace"] = VALUE_WHITESPACE_CHARS
                node_preds.append(name_key_match_clause("n"))
        object_pred = ""
        if object_uuids:
            params["object_uuids"] = list(object_uuids)
            object_pred = "m['uuid'] IN $object_uuids"
        cursor_filters: list[str] = []
        cursor_uuid_pred = ""
        if after_subject_uuid or after_predicate or after_relationship_uuid:
            params["after_subject_uuid"] = after_subject_uuid or ""
            params["after_predicate"] = normalize_predicate(after_predicate or "")
            cursor_uuid_pred = "n['uuid'] >= $after_subject_uuid"
            if after_relationship_uuid:
                params["after_relationship_uuid"] = after_relationship_uuid
                cursor_filters.append(
                    "(n['uuid'] > $after_subject_uuid OR "
                    "(n['uuid'] = $after_subject_uuid AND pred_key > $after_predicate) OR "
                    "(n['uuid'] = $after_subject_uuid AND pred_key = $after_predicate "
                    "AND r['uuid'] > $after_relationship_uuid))"
                )
            else:
                cursor_filters.append(
                    "(n['uuid'] > $after_subject_uuid OR "
                    "(n['uuid'] = $after_subject_uuid AND pred_key > $after_predicate))"
                )
        match_block, count_block = self._conflict_scan_match_blocks(
            node_preds=node_preds,
            object_pred=object_pred,
            rel_filters=rel_filters,
            cursor_uuid_pred=cursor_uuid_pred,
        )
        pred_key = stored_or_computed_pred_key("r")
        cursor_where = (
            ("WHERE " + " AND ".join(cursor_filters) + "\n") if cursor_filters else ""
        )
        cypher_query = (
            match_block
            + "WITH n, r, m, "
            + pred_key
            + " AS pred_key\n"
            + cursor_where
            + "RETURN n['uuid'] AS n_uuid, n['name'] AS n_name, labels(n) AS n_labels,\n"
            "    n['description'] AS n_description, properties(n) AS n_properties,\n"
            "    type(r) AS rel_type, r['description'] AS rel_description,\n"
            "    properties(r) AS rel_properties, r['uuid'] AS rel_uuid,\n"
            "    m['uuid'] AS m_uuid, m['name'] AS m_name, labels(m) AS m_labels,\n"
            "    m['description'] AS m_description, properties(m) AS m_properties\n"
            "ORDER BY n['uuid'], pred_key, r['uuid'], elementId(r)\n"
            "SKIP $skip LIMIT $limit"
        )
        count_query = count_block + "RETURN count(r) AS total"
        count_params = {
            key: value
            for key, value in params.items()
            if key
            not in {
                "after_subject_uuid",
                "after_predicate",
                "after_relationship_uuid",
            }
        }
        result = self._run_query(cypher_query, brain_id, params)
        count_result = self._run_query(
            count_query, brain_id, count_params, ensure=False
        )
        total = 0
        if count_result and count_result.records:
            total = count_result.records[0].get("total") or 0
        triples: list[tuple[Node, Predicate, Node]] = []
        for record in result.records:
            rel_props = self._python_properties(record.get("rel_properties"))
            triples.append(
                (
                    Node(
                        uuid=str(record.get("n_uuid") or ""),
                        name=str(record.get("n_name") or ""),
                        labels=list(record.get("n_labels") or []),
                        description=record.get("n_description") or "",
                        properties=self._python_properties(record.get("n_properties")),
                    ),
                    Predicate(
                        uuid=str(record.get("rel_uuid") or rel_props.get("uuid") or ""),
                        name=str(record.get("rel_type") or ""),
                        description=record.get("rel_description") or "",
                        properties=rel_props,
                        deprecated=rel_props.get("deprecated", False),
                    ),
                    Node(
                        uuid=str(record.get("m_uuid") or ""),
                        name=str(record.get("m_name") or ""),
                        labels=list(record.get("m_labels") or []),
                        description=record.get("m_description") or "",
                        properties=self._python_properties(record.get("m_properties")),
                    ),
                )
            )
        return triples, int(total)

    def search_entities(
        self,
        brain_id: str,
        limit: int = 10,
        skip: int = 0,
        node_labels: Optional[list[str]] = None,
        node_uuids: Optional[list[str]] = None,
        query_text: Optional[str] = None,
    ) -> SearchEntitiesResult:
        """
        Search the entities of the graph.
        """
        filters = []
        params: dict[str, Any] = {
            "skip": require_limit(skip, name="skip"),
            "limit": require_limit(limit),
        }
        if node_labels:
            params["node_labels"] = self._clean_labels(node_labels)
            filters.append("ANY(lbl IN labels(n) WHERE lbl IN $node_labels)")
        if node_uuids:
            params["node_uuids"] = list(node_uuids)
            filters.append("n['uuid'] IN $node_uuids")
        if query_text:
            params["query_text"] = query_text
            filters.append(
                "(toLower(coalesce(n['name'], n['name'], '')) CONTAINS toLower($query_text))"
            )
        where_str = ("WHERE " + " AND ".join(filters)) if filters else ""
        cypher_query = (
            "MATCH (n)\n"
            + where_str
            + "\nRETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels, "
            "n['description'] as description,\n"
            "properties(n) as properties,\n"
            "n['polarity'] as polarity, n['happened_at'] as happened_at, "
            "n['last_updated'] as last_updated,\n"
            "n['observations'] as observations, n['metadata'] as metadata\n"
            "SKIP $skip\n"
            "LIMIT $limit"
        )
        cypher_count = "MATCH (n)\n" + where_str + "\nRETURN count(n) AS total"
        result = self._run_query(cypher_query, brain_id, params, retry=True)
        count_result = self._run_query(
            cypher_count, brain_id, params, retry=True, ensure=False
        )
        total = 0
        if count_result and count_result.records:
            total = count_result.records[0].get("total") or 0

        nodes: list[Node] = []
        for record in result.records:
            properties_record = record.get("properties") or {}
            name = (
                record.get("name")
                or properties_record.get("name")
                or properties_record.get("Name")
                or record.get("uuid")
            )
            description = (
                record.get("description")
                or properties_record.get("description")
                or properties_record.get("Description")
            )
            uuid = record.get("uuid") or properties_record.get("uuid") or name
            labels = record.get("labels") or properties_record.get("labels") or []
            properties = _jsonable_neo4j_value(
                self._python_properties(properties_record)
            )
            nodes.append(
                Node(
                    uuid=str(uuid),
                    name=str(name) if name is not None else str(uuid),
                    labels=list(labels),
                    description=description,
                    properties=properties,
                )
            )
        return SearchEntitiesResult(results=nodes, total=total)

    def deprecate_relationship(
        self,
        subject: Node,
        predicate: Predicate,
        object: Node,
        brain_id: str,
    ) -> Tuple[Node, Predicate, Node] | None:
        """
        Deprecate a relationship from the graph.
        """
        subject_labels = self._quoted_labels(subject.labels)
        object_labels = self._quoted_labels(object.labels)
        rel_type = self._quoted_rel_type(predicate.name)
        cypher_query = (
            "MATCH (a:" + subject_labels + ") WHERE a['name'] = $subject_name\n"
            "MATCH (b:" + object_labels + ") WHERE b['name'] = $object_name\n"
            "MATCH (a)-[r:" + rel_type + "]->(b)\n"
            "SET r['deprecated'] = true,\n"
            "    r['valid_to'] = coalesce(r['valid_to'], $closed_at),\n"
            "    r['invalid_at'] = coalesce(r['invalid_at'], $closed_at),\n"
            "    r['retired_reason'] = coalesce(r['retired_reason'], $retired_reason)\n"
            "RETURN a['uuid'] as a_uuid, a['name'] as a_name, labels(a) as a_labels, "
            "a['description'] as a_description, properties(a) as a_properties,\n"
            "    b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, "
            "b['description'] as b_description, properties(b) as b_properties,\n"
            "    r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, "
            "properties(r) as r_properties"
        )
        from src.core.saving.validity import format_instant, utc_now

        result = self._run_query(
            cypher_query,
            brain_id,
            {
                "subject_name": subject.name,
                "object_name": object.name,
                "closed_at": format_instant(utc_now()),
                "retired_reason": "janitor deprecated relationship",
            },
        )
        if result.records:
            return (
                Node(
                    uuid=result.records[0].get("a_uuid", "") or "",
                    name=result.records[0].get("a_name", "") or "",
                    labels=result.records[0].get("a_labels", []) or [],
                    description=result.records[0].get("a_description", "") or "",
                    properties=self._python_properties(result.records[0].get("a_properties", {}) or {}),
                ),
                Predicate(
                    name=result.records[0].get("r_type", "") or "",
                    description=result.records[0].get("r_description", "") or "",
                    direction=result.records[0].get("r_direction", "neutral"),
                ),
                Node(
                    uuid=result.records[0].get("b_uuid", "") or "",
                    name=result.records[0].get("b_name", "") or "",
                    labels=result.records[0].get("b_labels", []) or [],
                    description=result.records[0].get("b_description", "") or "",
                    properties=self._python_properties(result.records[0].get("b_properties", {}) or {}),
                ),
            )
        return None

    def update_properties(
        self,
        uuid: str,
        updating: Literal["node", "relationship"],
        brain_id: str,
        new_properties: dict,
        properties_to_remove: list[str],
        expected_open: bool = False,
    ) -> Node | Predicate | None:
        """
        Update properties on a node or relationship identified by UUID.

        Sets and/or removes properties on the matched entity and returns the updated representation.

        Parameters:
            uuid (str): UUID of the node or relationship to update.
            updating (Literal["node", "relationship"]): Whether to update a node or a relationship.
            brain_id (str): Target database identifier.
            new_properties (dict): Mapping of property keys to values to set or update on the entity.
            properties_to_remove (list[str]): List of property keys to remove from the entity.

        Returns:
            Node | Predicate | None: A `Node` when a node was updated, a `Predicate` when a relationship was updated, or `None` if no matching entity was found.
        """

        params: dict[str, Any] = {"uuid": uuid}
        set_parts = []
        name_value = None
        for idx, (property_name, value) in enumerate(new_properties.items()):
            key_name = "set_key_" + str(idx)
            value_name = "set_val_" + str(idx)
            cleaned_key = self._clean_property_key(property_name)
            params[key_name] = cleaned_key
            params[value_name] = self._bind_property_value(value)
            set_parts.append("t[$" + key_name + "] = $" + value_name)
            if updating == "node" and cleaned_key == "name":
                name_value = value
        if name_value is not None:
            params["name_key"] = normalize_value(
                name_value if isinstance(name_value, str) else str(name_value or "")
            )
            set_parts.append("t['name_key'] = $name_key")

        remove_parts = []
        for idx, property_name in enumerate(properties_to_remove):
            key_name = "rm_key_" + str(idx)
            cleaned_key = self._clean_property_key(property_name)
            params[key_name] = cleaned_key
            remove_parts.append("t[$" + key_name + "] = null")
            if updating == "node" and cleaned_key == "name":
                remove_parts.append("t['name_key'] = null")

        properties_set_op = ("SET " + ", ".join(set_parts)) if set_parts else ""
        properties_remove_op = ("SET " + ", ".join(remove_parts)) if remove_parts else ""

        open_guard = ""
        if expected_open and updating == "relationship":
            open_guard = (
                " AND t['valid_to'] IS NULL AND t['invalid_at'] IS NULL"
            )
        if updating == "node":
            cypher_query = (
                "MATCH (t) WHERE t['uuid'] = $uuid\n"
                + properties_set_op
                + "\n"
                + properties_remove_op
                + "\nRETURN t['uuid'] as uuid, t['name'] as name, labels(t) as labels, "
                "t['description'] as description, properties(t) as properties"
            )
        elif updating == "relationship":
            cypher_query = (
                "MATCH ()-[t]->() WHERE t['uuid'] = $uuid"
                + open_guard
                + "\n"
                + properties_set_op
                + "\n"
                + properties_remove_op
                + "\nRETURN t, type(t) AS rel_type, t['description'] AS rel_description, "
                "properties(t) as properties"
            )

        result = self._run_query(cypher_query, brain_id, params)

        if result.records:
            if updating == "node":
                return Node(
                    uuid=result.records[0].get("uuid", "") or "",
                    name=result.records[0].get("name", "") or "",
                    labels=result.records[0].get("labels", []) or [],
                    description=result.records[0].get("description", "") or "",
                    properties=self._python_properties(result.records[0].get("properties", {}) or {}),
                )
            elif updating == "relationship":
                return Predicate(
                    name=result.records[0].get("rel_type", "") or "",
                    description=result.records[0].get("rel_description", "") or "",
                    direction=result.records[0].get("direction", "neutral"),
                )
        return None

    def get_graph_relationship_types(self, brain_id: str) -> list[str]:
        """
        Return all relationship type names present in the specified brain (database).

        Parameters:
            brain_id (str): Target database name to query for relationship types.

        Returns:
            list[str]: A list of relationship type names found in the graph.
        """
        cypher_query = """
        CALL db.relationshipTypes() YIELD relationshipType
        RETURN relationshipType
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["relationshipType"] for record in result.records]

    def get_graph_node_types(self, brain_id: str) -> list[str]:
        """
        Return the set of node label types present in the specified graph database.

        Parameters:
            brain_id (str): The target database/graph identifier to query.

        Returns:
            list[str]: A list of node label strings found in the database.
        """
        cypher_query = """
        CALL db.labels() YIELD label
        RETURN label
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["label"] for record in result.records]

    def get_graph_node_properties(self, brain_id: str) -> list[str]:
        """
        Return all distinct node property keys present in the database, ordered alphabetically.

        Returns:
            properties (list[str]): Sorted list of distinct property key names used on nodes.
        """
        cypher_query = """
        MATCH (n)
        UNWIND keys(n) AS property
        RETURN DISTINCT property
        ORDER BY property
        """
        self.ensure_database(brain_id)
        result = self.driver.execute_query(cypher_query, database_=brain_id)
        return [record["property"] for record in result.records]

    def update_node(
        self,
        uuid: str,
        brain_id: str,
        new_name: Optional[str] = None,
        new_description: Optional[str] = None,
        new_labels: Optional[list[str]] = None,
        new_properties: Optional[dict] = None,
        properties_to_remove: Optional[list[str]] = None,
    ) -> Node | None:
        """
        Update the node identified by `uuid` with the provided name, description, labels, and property changes.

        If `new_properties` is provided, only properties that are new or whose values differ from the existing node are set; existing properties not mentioned are left unchanged. If `properties_to_remove` is provided, those properties are removed. If `new_labels` is provided, existing labels are removed (if the node was loaded) and replaced with the cleaned `new_labels`. If no changes are specified, the function returns the existing node (or None if not found) without executing an update.

        Parameters:
            uuid (str): UUID of the node to update.
            brain_id (str): Target database/brain identifier.
            new_name (Optional[str]): New value for the node's `name` property.
            new_description (Optional[str]): New value for the node's `description` property.
            new_labels (Optional[list[str]]): New labels to assign to the node; labels will be cleaned and applied.
            new_properties (Optional[dict]): Properties to add or update; only keys that are new or changed are applied when the existing node can be loaded.
            properties_to_remove (Optional[list[str]]): Property keys to remove from the node.

        Returns:
            Node or None: The updated Node when the update succeeds, the existing Node if no changes were requested, or `None` if the node does not exist or no update occurred.
        """
        operations = []
        params: dict[str, Any] = {"uuid": uuid}

        existing_node = None
        if new_properties:
            existing_node = self.get_by_uuid(uuid, brain_id)
            if not existing_node:
                return None

        if new_name:
            params["new_name"] = new_name
            params["name_key"] = normalize_value(new_name)
            operations.append("n['name'] = $new_name")
            operations.append("n['name_key'] = $name_key")

        if new_description:
            params["new_description"] = new_description
            operations.append("n['description'] = $new_description")

        property_items = []
        if new_properties and existing_node:
            existing_properties = existing_node.properties or {}
            for property_key, new_value in new_properties.items():
                existing_value = existing_properties.get(property_key)
                if (
                    property_key not in existing_properties
                    or existing_value != new_value
                ):
                    property_items.append((property_key, new_value))
        elif new_properties:
            property_items = list(new_properties.items())

        for idx, (property_key, new_value) in enumerate(property_items):
            key_name = "prop_key_" + str(idx)
            value_name = "prop_val_" + str(idx)
            cleaned_key = self._clean_property_key(property_key)
            params[key_name] = cleaned_key
            params[value_name] = self._bind_property_value(new_value)
            operations.append("n[$" + key_name + "] = $" + value_name)
            if cleaned_key == "name" and "name_key" not in params:
                params["name_key"] = normalize_value(
                    new_value if isinstance(new_value, str) else str(new_value or "")
                )
                operations.append("n['name_key'] = $name_key")

        set_clause = ("SET " + ", ".join(operations)) if operations else ""

        remove_clause = ""
        if properties_to_remove:
            remove_parts = []
            for idx, prop in enumerate(properties_to_remove):
                key_name = "rm_key_" + str(idx)
                params[key_name] = self._clean_property_key(prop)
                remove_parts.append("n[$" + key_name + "] = null")
            remove_clause = "SET " + ", ".join(remove_parts)

        labels_clause = ""
        if new_labels:
            cleaned_labels = self._quoted_labels(new_labels)
            node_for_labels = existing_node
            if not node_for_labels:
                node_for_labels = self.get_by_uuid(uuid, brain_id)
            if node_for_labels:
                current_labels = node_for_labels.labels or []
                if current_labels:
                    labels_clause = "REMOVE n:" + self._quoted_labels(current_labels) + "\n"
            labels_clause += "SET n:" + cleaned_labels

        if not set_clause and not remove_clause and not labels_clause:
            return existing_node if existing_node else self.get_by_uuid(uuid, brain_id)

        cypher_query = (
            "MATCH (n)\n"
            "WHERE n['uuid'] = $uuid\n"
            + set_clause
            + "\n"
            + remove_clause
            + "\n"
            + labels_clause
            + "\nRETURN n['uuid'] as uuid, n['name'] as name, labels(n) as labels,\n"
            "    n['description'] as description, properties(n) as properties"
        )

        result = self._run_query(cypher_query, brain_id, params)

        if result.records:
            return Node(
                uuid=result.records[0].get("uuid", "") or "",
                name=result.records[0].get("name", "") or "",
                labels=result.records[0].get("labels", []) or [],
                description=result.records[0].get("description", "") or "",
                properties=self._python_properties(result.records[0].get("properties", {}) or {}),
            )

        return None

    def get_schema(self, brain_id: str) -> dict:
        """
        Retrieve the graph schema for the given brain, including node labels, relationship types, and event names.

        Parameters:
            brain_id (str): Identifier of the Neo4j database/brain to query.

        Returns:
            dict: A dictionary with keys:
                - "labels": list of node label names (str).
                - "relationships": list of relationship type names (str).
                - "event_names": list of node names (str) for nodes labeled "EVENT".
        """
        self.ensure_database(brain_id)

        labels_query = "CALL db.labels() YIELD label RETURN label"
        relationships_query = (
            "CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType"
        )
        event_names_query = "MATCH (n) WHERE 'EVENT' IN labels(n) RETURN n.name as name"

        labels_result = self.driver.execute_query(labels_query, database_=brain_id)
        relationships_result = self.driver.execute_query(
            relationships_query, database_=brain_id
        )
        event_names_result = self.driver.execute_query(
            event_names_query, database_=brain_id
        )

        labels = [record["label"] for record in labels_result.records]
        relationships = [
            record["relationshipType"] for record in relationships_result.records
        ]
        event_names = [record["name"] for record in event_names_result.records]

        return {
            "labels": labels,
            "relationships": relationships,
            "event_names": event_names,
        }

    def get_2nd_degree_hops(
        self,
        from_: List[str],
        flattened: bool,
        vector_store_adapter: VectorStoreClient,
        brain_id: str,
    ) -> Dict[str, List[Tuple[Predicate, Node, List[Tuple[Predicate, Node]]]]]:
        """
        Retrieve second-degree neighbor nodes from the given starting nodes.

        Parameters:
            from_ (List[str]): List of node UUIDs to start the hop from.
            flattened (bool): Whether to flatten the result structure.
            vector_store_adapter (VectorStoreClient): Adapter to the vector store.
            brain_id (str): Identifier of the brain or graph context.

        Returns:
            Dict[str, List[Tuple[Predicate, Node, List[Tuple[Predicate, Node]]]]]: Mapping from each starting node UUID to a list of tuples containing
                a predicate to a neighbor node, the neighbor node itself, and a list of tuples for that neighbor's predicates and their connected nodes.
        """
        return super().get_2nd_degree_hops(
            from_, flattened, vector_store_adapter, brain_id
        )

    def check_node_existence(
        self,
        uuid: str,
        name: str,
        labels: list[str],
        brain_id: str,
    ) -> bool:
        """
        Determine whether a node with the given UUID, name, and labels exists in the specified database.

        Parameters:
            uuid (str): Node identifier to match.
            name (str): Node name to match.
            labels (list[str]): All labels the node must have.
            brain_id (str): Target database name.

        Returns:
            bool: True if a node matching the UUID, name, and labels exists, False otherwise.
        """
        cypher_query = (
            "MATCH (n:" + self._quoted_labels(labels) + ")\n"
            "WHERE n['name'] = $name\n"
            "AND n['uuid'] = $uuid\n"
            "RETURN n"
        )
        result = self._run_query(
            cypher_query, brain_id, {"uuid": uuid, "name": name}
        )
        return len(result.records) > 0

    def get_neighborhood(
        self, node: Node | str, depth: int, brain_id: str
    ) -> list[dict]:
        """
        Retrieve the neighborhood of a node up to a specified depth as a nested structure.

        Parameters:
            node (Node | str): The starting node or its UUID.
            depth (int): Maximum number of hops to traverse; must be >= 1.
            brain_id (str): Identifier for the brain/graph to scope the query.

        Returns:
            list[dict]: A list of neighbor dictionaries. Each dictionary contains the keys
            `node` (the neighboring Node), `predicate` (the connecting Predicate),
            `direction` (relationship direction relative to the starting node), and
            `neighbors` (a list of child neighbor dictionaries with the same shape).
        """
        if depth < 1:
            return []
        node_uuid = node.uuid if isinstance(node, Node) else node
        return self._get_neighborhood_recursive(node_uuid, depth, brain_id, set())

    def _get_neighborhood_recursive(
        self, node_uuid: str, depth: int, brain_id: str, path_visited: set[str]
    ) -> list[dict]:
        """
        Recursively collects neighboring nodes and their connecting predicates up to the specified depth.

        Parameters:
            node_uuid (str): UUID of the node to start traversal from.
            depth (int): Maximum number of hops to traverse; values less than 1 result in no neighbors.
            brain_id (str): Database/brain identifier to run the query against.
            path_visited (set[str]): Set of node UUIDs already visited in the current traversal path; used to prevent cycles.

        Returns:
            list[dict]: A list of neighbor entries. Each entry is a dict with keys:
                - "predicate": a Predicate instance describing the relationship from the current node to the neighbor.
                - "node": a Node instance representing the neighboring node.
                - "neighbors": a list of nested neighbor entries (same structure) for further hops.
        """
        if depth < 1 or node_uuid in path_visited:
            return []

        path_visited = path_visited.copy()
        path_visited.add(node_uuid)

        cypher_query = """
        MATCH (n)-[r]-(m)
        WHERE n['uuid'] = $uuid
        RETURN 
            r as rel,
            type(r) as rel_type,
            r['description'] as rel_description,
            properties(r) as rel_properties,
            r['flow_key'] as rel_flowkey,
            r['uuid'] as rel_uuid,
            r['last_updated'] as rel_last_updated,
            r['observations'] as rel_observations,
            r['amount'] as rel_amount,
            CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction,
            m['uuid'] as m_uuid,
            m['name'] as m_name,
            labels(m) as m_labels,
            m['description'] as m_description,
            properties(m) as m_properties,
            m['polarity'] as m_polarity,
            m['metadata'] as m_metadata,
            m['happened_at'] as m_happened_at,
            m['last_updated'] as m_last_updated,
            m['observations'] as m_observations
        """

        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            cypher_query,
            parameters_={"uuid": node_uuid},
            database_=brain_id,
        )

        neighbors = []
        for record in result.records:
            neighbor_node_uuid = record.get("m_uuid", "")
            if neighbor_node_uuid in path_visited:
                continue

            neighbor_node = Node(
                uuid=neighbor_node_uuid,
                name=record.get("m_name", "") or "",
                labels=record.get("m_labels", []) or [],
                description=record.get("m_description", "") or "",
                properties=self._python_properties(record.get("m_properties", {})),
                polarity=record.get("m_polarity", "neutral"),
                metadata=self._python_properties(record.get("m_metadata", {})),
                happened_at=record.get("m_happened_at", "") or "",
                last_updated=self._python_datetime(record.get("m_last_updated")),
                observations=self._decode_observations(record.get("m_observations")),
            )

            predicate = Predicate(
                name=record.get("rel_type", "") or "",
                description=record.get("rel_description", "") or "",
                direction=record.get("direction", "neutral"),
                properties=self._python_properties(record.get("rel_properties", {})),
                flow_key=record.get("rel_flowkey", "") or "",
                uuid=record.get("rel_uuid", "") or "",
                last_updated=self._python_datetime(record.get("rel_last_updated")),
                observations=self._decode_observations(record.get("rel_observations")),
                amount=record.get("rel_amount"),
            )

            nested_neighbors = self._get_neighborhood_recursive(
                neighbor_node_uuid, depth - 1, brain_id, path_visited
            )

            neighbors.append(
                {
                    "predicate": predicate,
                    "node": neighbor_node,
                    "neighbors": nested_neighbors,
                }
            )

        return neighbors

    def get_event_centric_neighbors(
        self,
        nodes: list[Node | str],
        brain_id: str,
        as_of: str | None = None,
    ) -> List[Tuple[Node, Predicate, Node, Predicate, Node]]:
        """
        Retrieve the event-centric neighbors of a node.
        """
        if len(nodes) == 0:
            return []
        if isinstance(nodes[0], str):
            node_uuids = nodes
        else:
            node_uuids = [node.uuid for node in nodes]
        params: dict[str, Any] = {"node_uuids": list(node_uuids)}
        as_of_filter = ""
        if as_of:
            params["as_of"] = as_of
            as_of_filter = (
                "AND "
                + relationship_as_of_match_clause("r")
                + "\nAND "
                + relationship_as_of_match_clause("r2")
                + "\n"
            )
        cypher_query = (
            "MATCH (n)-[r]-(m)-[r2]-(b)\n"
            "WHERE n['uuid'] IN $node_uuids\n"
            "AND r2['flow_key'] = r['flow_key']\n"
            "AND type(r) <> 'HUB_BRIDGE'\n"
            "AND type(r2) <> 'HUB_BRIDGE'\n"
            + as_of_filter
            + "RETURN\n"
            "    n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties, n['polarity'] as n_polarity, n['metadata'] as n_metadata, n['happened_at'] as n_happened_at, n['last_updated'] as n_last_updated, n['observations'] as n_observations,\n"
            "    r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties, r['flow_key'] as r_flow_key, r['last_updated'] as r_last_updated, r['observations'] as r_observations, r['amount'] as r_amount,\n"
            "    CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS r_direction,\n"
            "    m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations,\n"
            "    r2['uuid'] as r2_uuid, type(r2) as r2_type, r2['description'] as r2_description, properties(r2) as r2_properties, r2['flow_key'] as r2_flow_key, r2['last_updated'] as r2_last_updated, r2['observations'] as r2_observations, r2['amount'] as r2_amount,\n"
            "    CASE WHEN startNode(r2) = m THEN 'out' ELSE 'in' END AS r2_direction,\n"
            "    b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties, b['polarity'] as b_polarity, b['metadata'] as b_metadata, b['happened_at'] as b_happened_at, b['last_updated'] as b_last_updated, b['observations'] as b_observations"
        )
        result = self._run_query(cypher_query, brain_id, params)
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=self._python_properties(record.get("n_properties", {})),
                    polarity=record.get("n_polarity", "neutral"),
                    metadata=self._python_properties(record.get("n_metadata", {})),
                    happened_at=record.get("n_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("n_last_updated")),
                    observations=self._decode_observations(record.get("n_observations")),
                ),
                Predicate(
                    uuid=record.get("r_uuid", "") or "",
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction=record.get("r_direction", "neutral"),
                    properties=self._python_properties(record.get("r_properties", {})),
                    flow_key=record.get("r_flow_key", "") or "",
                    last_updated=self._python_datetime(record.get("r_last_updated")),
                    observations=self._decode_observations(record.get("r_observations")),
                    amount=record.get("r_amount"),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=self._python_properties(record.get("m_properties", {})),
                    polarity=record.get("m_polarity", "neutral"),
                    metadata=self._python_properties(record.get("m_metadata", {})),
                    happened_at=record.get("m_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("m_last_updated")),
                    observations=self._decode_observations(record.get("m_observations")),
                ),
                Predicate(
                    uuid=record.get("r2_uuid", "") or "",
                    name=record.get("r2_type", "") or "",
                    description=record.get("r2_description", "") or "",
                    direction=record.get("r2_direction", "neutral"),
                    properties=self._python_properties(record.get("r2_properties", {})),
                    flow_key=record.get("r2_flow_key", "") or "",
                    last_updated=self._python_datetime(record.get("r2_last_updated")),
                    observations=self._decode_observations(record.get("r2_observations")),
                    amount=record.get("r2_amount"),
                ),
                Node(
                    uuid=record.get("b_uuid", "") or "",
                    name=record.get("b_name", "") or "",
                    labels=record.get("b_labels", []) or [],
                    description=record.get("b_description", "") or "",
                    properties=self._python_properties(record.get("b_properties", {})),
                    polarity=record.get("b_polarity", "neutral"),
                    metadata=self._python_properties(record.get("b_metadata", {})),
                    happened_at=record.get("b_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("b_last_updated")),
                    observations=self._decode_observations(record.get("b_observations")),
                ),
            )
            for record in result.records
        ]

    def get_nexts_by_flow_key(
        self, predicates: list[PredicateWithFlowKey], brain_id: str
    ) -> List[Tuple[Node, Predicate, Node]]:
        """
        Retrieve the next connected node tuple(s) for a relationship identified by a flow key, grouped by the predicate UUID.

        Parameters:
            predicates (list[PredicateWithFlowKey]): A list of predicates with their flow keys.
            brain_id (str): Database name (brain) to execute the query against.

        Returns:
            Dict[str, List[Tuple[Node, Predicate, Node]]]: A dictionary mapping predicate UUIDs to lists of (subject node, predicate, object node) tuples that are the next nodes matching the provided flow key; empty dictionary if none are found for any predicate UUID.
        """
        res = {}
        for predicate in predicates:
            cypher_query = """
            MATCH ()-[r]-(m)-[r2]-(b)
            WHERE r['uuid'] = $predicate_uuid
            AND r2['flow_key'] = $flow_key
            RETURN
                m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations,
                r2['uuid'] as r2_uuid, type(r2) as r2_type, r2['description'] as r2_description, properties(r2) as r2_properties, r2['flow_key'] as r2_flow_key, r2['last_updated'] as r2_last_updated, r2['observations'] as r2_observations, r2['amount'] as r2_amount,
                CASE WHEN startNode(r2) = m THEN 'out' ELSE 'in' END AS r2_direction,
                b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties, b['polarity'] as b_polarity, b['metadata'] as b_metadata, b['happened_at'] as b_happened_at, b['last_updated'] as b_last_updated, b['observations'] as b_observations
            """
            self.ensure_database(brain_id)
            result = self.driver.execute_query(
                cypher_query,
                parameters_={
                    "predicate_uuid": predicate["predicate_uuid"],
                    "flow_key": predicate["flow_key"],
                },
                database_=brain_id,
            )
            res[predicate["predicate_uuid"]] = [
                (
                    Node(
                        uuid=record.get("m_uuid", "") or "",
                        name=record.get("m_name", "") or "",
                        labels=record.get("m_labels", []) or [],
                        description=record.get("m_description", "") or "",
                        properties=self._python_properties(record.get("m_properties", {})),
                        polarity=record.get("m_polarity", "neutral"),
                        metadata=self._python_properties(record.get("m_metadata", {})),
                        happened_at=record.get("m_happened_at", "") or "",
                        last_updated=self._python_datetime(record.get("m_last_updated")),
                        observations=self._decode_observations(record.get("m_observations")),
                    ),
                    Predicate(
                        uuid=record.get("r2_uuid", "") or "",
                        name=record.get("r2_type", "") or "",
                        description=record.get("r2_description", "") or "",
                        direction=record.get("r2_direction", "neutral"),
                        properties=self._python_properties(record.get("r2_properties", {})),
                        flow_key=record.get("r2_flow_key", "") or "",
                        last_updated=self._python_datetime(record.get("r2_last_updated")),
                        observations=self._decode_observations(record.get("r2_observations")),
                        amount=record.get("r2_amount"),
                    ),
                    Node(
                        uuid=record.get("b_uuid", "") or "",
                        name=record.get("b_name", "") or "",
                        labels=record.get("b_labels", []) or [],
                        description=record.get("b_description", "") or "",
                        properties=self._python_properties(record.get("b_properties", {})),
                        polarity=record.get("b_polarity", "neutral"),
                        metadata=self._python_properties(record.get("b_metadata", {})),
                        happened_at=record.get("b_happened_at", "") or "",
                        last_updated=self._python_datetime(record.get("b_last_updated")),
                        observations=self._decode_observations(record.get("b_observations")),
                    ),
                )
                for record in result.records
            ]
        return res

    def get_triples_by_uuid(
        self, uuids: list[str], brain_id: str
    ) -> List[Tuple[Node, Predicate, Node]]:
        """
        Get triples by its UUID.
        """
        cypher_query = (
            "MATCH (n)-[r]-(m) WHERE r['uuid'] IN $uuids\n"
            "RETURN\n"
            "    n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties,\n"
            "    r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties,\n"
            "    m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties"
        )
        result = self._run_query(cypher_query, brain_id, {"uuids": list(uuids)})
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=self._python_properties(record.get("n_properties", {}) or {}),
                ),
                Predicate(
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction=record.get("r_direction", "neutral"),
                    properties=self._python_properties(record.get("r_properties", {}) or {}),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=self._python_properties(record.get("m_properties", {}) or {}),
                ),
            )
            for record in result.records
        ]

    def nodes_and_edges_citing(self, brain_id: str, chunk_ids: list[str], edge_uuids: list[str]):
        self.ensure_database(brain_id)
        wanted = [str(item) for item in chunk_ids if item]
        known = [str(item) for item in edge_uuids if item]
        node_rows = self.driver.execute_query(
            """
            MATCH (n)
            WHERE any(cid IN coalesce(n.source_chunk_ids, []) WHERE cid IN $chunk_ids)
               OR (
                   n.properties IS :: MAP
                   AND any(cid IN coalesce(n.properties.source_chunk_ids, []) WHERE cid IN $chunk_ids)
               )
               OR (
                   n.properties IS :: STRING
                   AND any(cid IN $chunk_ids WHERE n.properties CONTAINS ('"' + cid + '"'))
               )
            RETURN n['uuid'] AS uuid, n['name'] AS name, labels(n) AS labels,
                   n['description'] AS description, properties(n) AS properties
            """,
            parameters_={"chunk_ids": wanted},
            database_=brain_id,
        )
        nodes = [
            Node(
                uuid=str(record.get("uuid") or ""),
                name=str(record.get("name") or ""),
                labels=list(record.get("labels") or []),
                description=record.get("description") or "",
                properties=self._python_properties(record.get("properties") or {}),
            )
            for record in node_rows.records
            if record.get("uuid")
        ]
        edge_rows = self.driver.execute_query(
            """
            MATCH (a)-[r]->(b)
            WHERE r.uuid IN $edge_uuids
               OR any(cid IN coalesce(r.source_chunk_ids, []) WHERE cid IN $chunk_ids)
               OR (
                   r.properties IS :: MAP
                   AND any(cid IN coalesce(r.properties.source_chunk_ids, []) WHERE cid IN $chunk_ids)
               )
               OR (
                   r.properties IS :: STRING
                   AND any(cid IN $chunk_ids WHERE r.properties CONTAINS ('"' + cid + '"'))
               )
            RETURN a['uuid'] AS tail, b['uuid'] AS tip, type(r) AS rel_type,
                   r['description'] AS description, properties(r) AS properties
            """,
            parameters_={"chunk_ids": wanted, "edge_uuids": known},
            database_=brain_id,
        )
        triples = []
        for record in edge_rows.records:
            properties = self._python_properties(record.get("properties") or {})
            rel_uuid = str(properties.get("uuid") or "")
            triples.append(
                (
                    Node(uuid=str(record.get("tail") or ""), name="", labels=[], properties={}),
                    Predicate(
                        uuid=rel_uuid,
                        name=str(record.get("rel_type") or ""),
                        description=str(record.get("description") or ""),
                        properties=properties,
                    ),
                    Node(uuid=str(record.get("tip") or ""), name="", labels=[], properties={}),
                )
            )
        return nodes, triples

    def remove_nodes(self, uuids: list[str], brain_id: str) -> list[Node]:
        """
        Remove nodes from the graph.
        """
        cypher_query = (
            "MATCH (n) WHERE n['uuid'] IN $uuids\n"
            "WITH n, {\n"
            "uuid: n['uuid'],\n"
            "name: n['name'],\n"
            "labels: labels(n),\n"
            "description: n['description'],\n"
            "properties: properties(n),\n"
            "polarity: n['polarity'],\n"
            "metadata: n['metadata'],\n"
            "happened_at: n['happened_at'],\n"
            "last_updated: n['last_updated'],\n"
            "observations: n['observations']\n"
            "} AS node\n"
            "DELETE n\n"
            "RETURN node"
        )
        result = self._run_query(cypher_query, brain_id, {"uuids": list(uuids)})
        return [
            self._node_from_stored_fields(record.get("node", {}) or {})
            for record in result.records
        ]

    def remove_orphan_nodes(self, uuids: list[str], brain_id: str) -> list[Node]:
        cypher_query = (
            "MATCH (n) WHERE n['uuid'] IN $uuids AND NOT (n)--()\n"
            "WITH n, {\n"
            "uuid: n['uuid'],\n"
            "name: n['name'],\n"
            "labels: labels(n),\n"
            "description: n['description'],\n"
            "properties: properties(n),\n"
            "polarity: n['polarity'],\n"
            "metadata: n['metadata'],\n"
            "happened_at: n['happened_at'],\n"
            "last_updated: n['last_updated'],\n"
            "observations: n['observations']\n"
            "} AS node\n"
            "DELETE n\n"
            "RETURN node"
        )
        result = self._run_query(cypher_query, brain_id, {"uuids": list(uuids)})
        return [
            self._node_from_stored_fields(record.get("node", {}) or {})
            for record in result.records
        ]

    def list_incident_relationship_uuids(self, uuids: list[str], brain_id: str) -> dict[str, list[str]]:
        result = self._run_query(
            "UNWIND $uuids AS uuid "
            "OPTIONAL MATCH (n) WHERE n['uuid'] = uuid "
            "OPTIONAL MATCH (n)-[r]-() "
            "RETURN uuid AS uuid, collect(DISTINCT r['uuid']) AS rels",
            brain_id,
            {"uuids": list(uuids)},
        )
        found = {str(uuid): [] for uuid in uuids}
        for record in result.records:
            node_uuid = str(record.get("uuid") or "")
            if node_uuid:
                found[node_uuid] = [str(item) for item in (record.get("rels") or []) if item]
        return found

    def remove_relationships(
        self,
        relationships: list[Tuple[NodeDict, PredicateDict, NodeDict]],
        brain_id: str,
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        Remove relationships from the graph. Matches each relationship either by
        predicate uuid (r.uuid) or by tip/tail node identifiers (node uuid or
        name + labels). Returns the list of deleted triples (tail, predicate, head).
        """
        self.ensure_database(brain_id)
        deleted: list[Tuple[Node, Predicate, Node]] = []
        by_rel_uuid: list[str] = []
        by_tip_tail: list[Tuple[NodeDict, PredicateDict, NodeDict]] = []
        for tail, pred, head in relationships:
            if pred.get("uuid"):
                by_rel_uuid.append(pred["uuid"])
            else:
                by_tip_tail.append((tail, pred, head))
        with_fields = """
            n['uuid'] AS n_uuid, n['name'] AS n_name, labels(n) AS n_labels, n['description'] AS n_description, properties(n) AS n_properties,
            r['uuid'] AS r_uuid, type(r) AS r_type, r['description'] AS r_description, properties(r) AS r_properties,
            m['uuid'] AS m_uuid, m['name'] AS m_name, labels(m) AS m_labels, m['description'] AS m_description, properties(m) AS m_properties
        """
        return_list = "n_uuid, n_name, n_labels, n_description, n_properties, r_uuid, r_type, r_description, r_properties, m_uuid, m_name, m_labels, m_description, m_properties"
        planned: list[tuple[str, dict[str, Any]]] = []
        for index, (tail, pred, head) in enumerate(by_tip_tail):
            params: dict[str, Any] = {}
            tail_match = self._node_match_cypher("n", tail, params, "tail" + str(index))
            head_match = self._node_match_cypher("m", head, params, "head" + str(index))
            rel_type = pred.get("name")
            if rel_type:
                rel_part = "[r:" + self._quoted_rel_type(rel_type) + "]"
            else:
                rel_part = "[r]"
            planned.append(
                (
                    "MATCH " + tail_match + "\n"
                    "MATCH " + head_match + "\n"
                    "MATCH (n)-" + rel_part + "-(m)\n"
                    "WITH n, r, m, " + with_fields.strip() + "\n"
                    "DELETE r\n"
                    "RETURN " + return_list,
                    params,
                )
            )
        if by_rel_uuid:
            cypher = (
                "MATCH (n)-[r]-(m) WHERE r['uuid'] IN $uuids\n"
                "WITH n, r, m, " + with_fields.strip() + "\n"
                "DELETE r\n"
                "RETURN " + return_list
            )
            result = self._run_query(
                cypher, brain_id, {"uuids": list(by_rel_uuid)}, ensure=False
            )
            for record in result.records:
                deleted.append(self._record_to_triple(record))
        for cypher, params in planned:
            result = self._run_query(cypher, brain_id, params, ensure=False)
            for record in result.records:
                deleted.append(self._record_to_triple(record))
        return deleted

    def _record_to_triple(self, record: Any) -> Tuple[Node, Predicate, Node]:
        return (
            Node(
                uuid=record.get("n_uuid", "") or "",
                name=record.get("n_name", "") or "",
                labels=record.get("n_labels", []) or [],
                description=record.get("n_description", "") or "",
                properties=self._python_properties(record.get("n_properties", {}) or {}),
            ),
            Predicate(
                uuid=record.get("r_uuid", "") or "",
                name=record.get("r_type", "") or "",
                description=record.get("r_description", "") or "",
                direction="neutral",
                properties=self._python_properties(record.get("r_properties", {}) or {}),
            ),
            Node(
                uuid=record.get("m_uuid", "") or "",
                name=record.get("m_name", "") or "",
                labels=record.get("m_labels", []) or [],
                description=record.get("m_description", "") or "",
                properties=self._python_properties(record.get("m_properties", {}) or {}),
            ),
        )

    def _node_match_cypher(
        self, alias: str, node: NodeDict, params: dict[str, Any], token: str
    ) -> str:
        if not node:
            raise InvalidCypherIdentifier(
                "Relationship endpoint is required",
                kind="endpoint",
                value=node,
            )
        if node.get("uuid"):
            pname = token + "_uuid"
            params[pname] = node["uuid"]
            return "(" + alias + ") WHERE " + alias + "['uuid'] = $" + pname
        labels = node.get("labels") or []
        name = node.get("name") or ""
        if not name:
            raise InvalidCypherIdentifier(
                "Relationship endpoint needs a uuid or name",
                kind="endpoint",
                value=node,
            )
        pname = token + "_name"
        params[pname] = name
        if labels:
            labels_part = self._quoted_labels(labels)
            return (
                "(" + alias + ":" + labels_part + ") WHERE "
                + alias + "['name'] = $" + pname
            )
        return "(" + alias + ") WHERE " + alias + "['name'] = $" + pname

    def list_relationships(
        self, subject: str, object: str, brain_id: str
    ) -> list[Tuple[Node, Predicate, Node]]:
        """
        List the relationships between the subject and object.
        """
        cypher_query = (
            "MATCH (n)-[r]-(m) WHERE n['uuid'] = $subject AND m['uuid'] = $object\n"
            "RETURN n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties, n['polarity'] as n_polarity, n['metadata'] as n_metadata, n['happened_at'] as n_happened_at, n['last_updated'] as n_last_updated, n['observations'] as n_observations,\n"
            "r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties, r['flow_key'] as r_flow_key, r['last_updated'] as r_last_updated, r['observations'] as r_observations, r['amount'] as r_amount,\n"
            "m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations"
        )
        result = self._run_query(
            cypher_query, brain_id, {"subject": subject, "object": object}
        )
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=self._python_properties(record.get("n_properties", {}) or {}),
                    polarity=record.get("n_polarity", "neutral"),
                    metadata=record.get("n_metadata", {}) or {},
                    happened_at=record.get("n_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("n_last_updated")),
                    observations=self._decode_observations(record.get("n_observations")),
                ),
                Predicate(
                    uuid=record.get("r_uuid", "") or "",
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction="neutral",
                    properties=self._python_properties(record.get("r_properties", {}) or {}),
                    flow_key=record.get("r_flow_key", "") or "",
                    last_updated=self._python_datetime(record.get("r_last_updated")),
                    observations=self._decode_observations(record.get("r_observations")),
                    amount=record.get("r_amount"),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=self._python_properties(record.get("m_properties", {}) or {}),
                    polarity=record.get("m_polarity", "neutral"),
                    metadata=record.get("m_metadata", {}) or {},
                    happened_at=record.get("m_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("m_last_updated")),
                    observations=self._decode_observations(record.get("m_observations")),
                ),
            )
            for record in result.records
        ]


    def get_event_hub_facts(
        self,
        event_uuids: list[str],
        brain_id: str,
    ) -> List[Tuple[Node, Predicate, Node, Predicate, Node]]:
        unique = sorted({str(u) for u in event_uuids if u})
        if not unique:
            return []
        cypher_query = (
            "MATCH (n)-[r]-(m)-[r2]-(b)\n"
            "WHERE m['uuid'] IN $event_uuids\n"
            "AND r2['flow_key'] = r['flow_key']\n"
            "AND type(r) <> 'HUB_BRIDGE'\n"
            "AND type(r2) <> 'HUB_BRIDGE'\n"
            "AND 'EVENT' IN labels(m)\n"
            "RETURN\n"
            "    n['uuid'] as n_uuid, n['name'] as n_name, labels(n) as n_labels, n['description'] as n_description, properties(n) as n_properties, n['polarity'] as n_polarity, n['metadata'] as n_metadata, n['happened_at'] as n_happened_at, n['last_updated'] as n_last_updated, n['observations'] as n_observations,\n"
            "    r['uuid'] as r_uuid, type(r) as r_type, r['description'] as r_description, properties(r) as r_properties, r['flow_key'] as r_flow_key, r['last_updated'] as r_last_updated, r['observations'] as r_observations, r['amount'] as r_amount,\n"
            "    CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS r_direction,\n"
            "    m['uuid'] as m_uuid, m['name'] as m_name, labels(m) as m_labels, m['description'] as m_description, properties(m) as m_properties, m['polarity'] as m_polarity, m['metadata'] as m_metadata, m['happened_at'] as m_happened_at, m['last_updated'] as m_last_updated, m['observations'] as m_observations,\n"
            "    r2['uuid'] as r2_uuid, type(r2) as r2_type, r2['description'] as r2_description, properties(r2) as r2_properties, r2['flow_key'] as r2_flow_key, r2['last_updated'] as r2_last_updated, r2['observations'] as r2_observations, r2['amount'] as r2_amount,\n"
            "    CASE WHEN startNode(r2) = m THEN 'out' ELSE 'in' END AS r2_direction,\n"
            "    b['uuid'] as b_uuid, b['name'] as b_name, labels(b) as b_labels, b['description'] as b_description, properties(b) as b_properties, b['polarity'] as b_polarity, b['metadata'] as b_metadata, b['happened_at'] as b_happened_at, b['last_updated'] as b_last_updated, b['observations'] as b_observations\n"
            "ORDER BY m_uuid, r_uuid, r2_uuid"
        )
        result = self._run_query(
            cypher_query, brain_id, {"event_uuids": unique}
        )
        return [
            (
                Node(
                    uuid=record.get("n_uuid", "") or "",
                    name=record.get("n_name", "") or "",
                    labels=record.get("n_labels", []) or [],
                    description=record.get("n_description", "") or "",
                    properties=self._python_properties(record.get("n_properties", {})),
                    polarity=record.get("n_polarity", "neutral"),
                    metadata=self._python_properties(record.get("n_metadata", {})),
                    happened_at=record.get("n_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("n_last_updated")),
                    observations=self._decode_observations(record.get("n_observations")),
                ),
                Predicate(
                    uuid=record.get("r_uuid", "") or "",
                    name=record.get("r_type", "") or "",
                    description=record.get("r_description", "") or "",
                    direction=record.get("r_direction", "neutral"),
                    properties=self._python_properties(record.get("r_properties", {})),
                    flow_key=record.get("r_flow_key", "") or "",
                    last_updated=self._python_datetime(record.get("r_last_updated")),
                    observations=self._decode_observations(record.get("r_observations")),
                    amount=record.get("r_amount"),
                ),
                Node(
                    uuid=record.get("m_uuid", "") or "",
                    name=record.get("m_name", "") or "",
                    labels=record.get("m_labels", []) or [],
                    description=record.get("m_description", "") or "",
                    properties=self._python_properties(record.get("m_properties", {})),
                    polarity=record.get("m_polarity", "neutral"),
                    metadata=self._python_properties(record.get("m_metadata", {})),
                    happened_at=record.get("m_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("m_last_updated")),
                    observations=self._decode_observations(record.get("m_observations")),
                ),
                Predicate(
                    uuid=record.get("r2_uuid", "") or "",
                    name=record.get("r2_type", "") or "",
                    description=record.get("r2_description", "") or "",
                    direction=record.get("r2_direction", "neutral"),
                    properties=self._python_properties(record.get("r2_properties", {})),
                    flow_key=record.get("r2_flow_key", "") or "",
                    last_updated=self._python_datetime(record.get("r2_last_updated")),
                    observations=self._decode_observations(record.get("r2_observations")),
                    amount=record.get("r2_amount"),
                ),
                Node(
                    uuid=record.get("b_uuid", "") or "",
                    name=record.get("b_name", "") or "",
                    labels=record.get("b_labels", []) or [],
                    description=record.get("b_description", "") or "",
                    properties=self._python_properties(record.get("b_properties", {})),
                    polarity=record.get("b_polarity", "neutral"),
                    metadata=self._python_properties(record.get("b_metadata", {})),
                    happened_at=record.get("b_happened_at", "") or "",
                    last_updated=self._python_datetime(record.get("b_last_updated")),
                    observations=self._decode_observations(record.get("b_observations")),
                ),
            )
            for record in result.records
        ]

    def rebuild_hub_bridge_index(self, brain_id: str) -> int:
        from src.core.saving.hub_bridges import (
            bridges_from_memberships,
            entity_event_memberships,
        )

        self.ensure_database(brain_id)
        cypher_rows = """
        MATCH (event)-[r]-(entity)
        WHERE 'EVENT' IN labels(event)
          AND NOT 'EVENT' IN labels(entity)
          AND type(r) <> 'HUB_BRIDGE'
        RETURN event['uuid'] AS event_uuid,
               entity['uuid'] AS entity_uuid,
               entity['name'] AS entity_name,
               type(r) AS rel_name
        """
        result = self.driver.execute_query(cypher_rows, database_=brain_id)
        rows = [
            (
                str(record.get("event_uuid") or ""),
                str(record.get("entity_uuid") or ""),
                str(record.get("entity_name") or ""),
                str(record.get("rel_name") or ""),
            )
            for record in result.records
        ]
        bridges = bridges_from_memberships(entity_event_memberships(rows))
        self.driver.execute_query(
            "MATCH ()-[r:HUB_BRIDGE]->() DELETE r",
            database_=brain_id,
        )
        for bridge in bridges:
            self.driver.execute_query(
                """
                MATCH (a {uuid: $event_a}), (b {uuid: $event_b})
                WHERE 'EVENT' IN labels(a) AND 'EVENT' IN labels(b)
                MERGE (a)-[r:HUB_BRIDGE {
                    shared_entity: $shared_entity
                }]->(b)
                SET r.shared_entity_name = $shared_entity_name,
                    r.weight = $weight,
                    r.uuid = $bridge_uuid,
                    r.pred_key = $pred_key
                """,
                parameters_={
                    "event_a": bridge.event_a,
                    "event_b": bridge.event_b,
                    "shared_entity": bridge.shared_entity,
                    "shared_entity_name": bridge.shared_entity_name,
                    "weight": float(bridge.weight),
                    "bridge_uuid": (
                        f"hub-bridge:{bridge.event_a}:{bridge.event_b}:"
                        f"{bridge.shared_entity}"
                    ),
                    "pred_key": normalize_predicate("HUB_BRIDGE"),
                },
                database_=brain_id,
            )
        if bridges:
            self._note_written_relationship_type(brain_id, "HUB_BRIDGE")
            self._note_written_conflict_rel_type(brain_id, "HUB_BRIDGE")
            self._ensure_uuid_index_for_rel_type(brain_id, "HUB_BRIDGE")
            self._ensure_validity_indexes(brain_id, pending_only=True)
            self._ensure_conflict_key_indexes(brain_id, pending_only=True)
        return len(bridges)

    def refresh_hub_bridges_for_entities(
        self, brain_id: str, entity_uuids: list[str]
    ) -> int:
        from src.core.saving.hub_bridges import (
            bridges_from_memberships,
            entity_event_memberships,
        )

        touched = sorted({str(u) for u in entity_uuids if u})
        if not touched:
            return self.rebuild_hub_bridge_index(brain_id)

        self.ensure_database(brain_id)
        cypher_rows = """
        MATCH (event)-[r]-(entity)
        WHERE 'EVENT' IN labels(event)
          AND NOT 'EVENT' IN labels(entity)
          AND type(r) <> 'HUB_BRIDGE'
          AND entity['uuid'] IN $entity_uuids
        RETURN event['uuid'] AS event_uuid,
               entity['uuid'] AS entity_uuid,
               entity['name'] AS entity_name,
               type(r) AS rel_name
        """
        result = self.driver.execute_query(
            cypher_rows,
            parameters_={"entity_uuids": touched},
            database_=brain_id,
        )
        rows = [
            (
                str(record.get("event_uuid") or ""),
                str(record.get("entity_uuid") or ""),
                str(record.get("entity_name") or ""),
                str(record.get("rel_name") or ""),
            )
            for record in result.records
        ]
        bridges = bridges_from_memberships(entity_event_memberships(rows))
        self.driver.execute_query(
            """
            MATCH ()-[r:HUB_BRIDGE]->()
            WHERE r.shared_entity IN $entity_uuids
            DELETE r
            """,
            parameters_={"entity_uuids": touched},
            database_=brain_id,
        )
        for bridge in bridges:
            self.driver.execute_query(
                """
                MATCH (a {uuid: $event_a}), (b {uuid: $event_b})
                WHERE 'EVENT' IN labels(a) AND 'EVENT' IN labels(b)
                MERGE (a)-[r:HUB_BRIDGE {
                    shared_entity: $shared_entity
                }]->(b)
                SET r.shared_entity_name = $shared_entity_name,
                    r.weight = $weight,
                    r.uuid = $bridge_uuid,
                    r.pred_key = $pred_key
                """,
                parameters_={
                    "event_a": bridge.event_a,
                    "event_b": bridge.event_b,
                    "shared_entity": bridge.shared_entity,
                    "shared_entity_name": bridge.shared_entity_name,
                    "weight": float(bridge.weight),
                    "bridge_uuid": (
                        f"hub-bridge:{bridge.event_a}:{bridge.event_b}:"
                        f"{bridge.shared_entity}"
                    ),
                    "pred_key": normalize_predicate("HUB_BRIDGE"),
                },
                database_=brain_id,
            )
        if bridges:
            self._note_written_relationship_type(brain_id, "HUB_BRIDGE")
            self._note_written_conflict_rel_type(brain_id, "HUB_BRIDGE")
            self._ensure_uuid_index_for_rel_type(brain_id, "HUB_BRIDGE")
            self._ensure_validity_indexes(brain_id, pending_only=True)
            self._ensure_conflict_key_indexes(brain_id, pending_only=True)
        return len(bridges)

    def get_hub_bridges(
        self,
        event_uuids: list[str],
        brain_id: str,
    ) -> list:
        from src.core.saving.hub_bridges import HubBridge

        unique = sorted({str(u) for u in event_uuids if u})
        if not unique:
            return []
        self.ensure_database(brain_id)
        result = self.driver.execute_query(
            """
            MATCH (a)-[r:HUB_BRIDGE]-(b)
            WHERE a['uuid'] IN $uuids OR b['uuid'] IN $uuids
            RETURN a['uuid'] AS event_a,
                   b['uuid'] AS event_b,
                   r.shared_entity AS shared_entity,
                   r.shared_entity_name AS shared_entity_name,
                   r.weight AS weight
            ORDER BY a['uuid'], b['uuid'], r.shared_entity
            """,
            parameters_={"uuids": unique},
            database_=brain_id,
        )
        bridges: list[HubBridge] = []
        seen: set[tuple[str, str, str]] = set()
        for record in result.records:
            a = str(record.get("event_a") or "")
            b = str(record.get("event_b") or "")
            entity = str(record.get("shared_entity") or "")
            if not a or not b or a == b:
                continue
            lo, hi = (a, b) if a < b else (b, a)
            key = (lo, hi, entity)
            if key in seen:
                continue
            seen.add(key)
            bridges.append(
                HubBridge(
                    event_a=lo,
                    event_b=hi,
                    shared_entity=entity,
                    shared_entity_name=str(record.get("shared_entity_name") or ""),
                    weight=float(record.get("weight") or 1.0),
                )
            )
        return bridges

    def get_fact_record(self, fact_id: str, brain_id: str) -> Optional[dict]:
        if not fact_id:
            return None
        params = {"uuid": fact_id}
        rel_query = (
            "MATCH (a)-[r]->(b)\n"
            "WHERE r['uuid'] = $uuid\n"
            "RETURN 'relationship' AS kind,\n"
            "       r['uuid'] AS uuid,\n"
            "       type(r) AS name,\n"
            "       coalesce(r['description'], '') AS description,\n"
            "       properties(r) AS properties,\n"
            "       a['uuid'] AS subject_uuid,\n"
            "       a['name'] AS subject_name,\n"
            "       labels(a) AS subject_labels,\n"
            "       b['uuid'] AS object_uuid,\n"
            "       b['name'] AS object_name,\n"
            "       labels(b) AS object_labels,\n"
            "       [] AS labels"
        )
        result = self._run_query(rel_query, brain_id, params)
        if result.records:
            return self._fact_row_from_record(result.records[0])
        node_query = (
            "MATCH (n)\n"
            "WHERE n['uuid'] = $uuid\n"
            "AND any(label IN labels(n) WHERE toUpper(label) = 'EVENT')\n"
            "RETURN 'node' AS kind,\n"
            "       n['uuid'] AS uuid,\n"
            "       n['name'] AS name,\n"
            "       coalesce(n['description'], '') AS description,\n"
            "       properties(n) AS properties,\n"
            "       null AS subject_uuid,\n"
            "       null AS subject_name,\n"
            "       [] AS subject_labels,\n"
            "       null AS object_uuid,\n"
            "       null AS object_name,\n"
            "       [] AS object_labels,\n"
            "       labels(n) AS labels"
        )
        result = self._run_query(node_query, brain_id, params, ensure=False)
        if result.records:
            return self._fact_row_from_record(result.records[0])
        return None

    def _fact_row_from_record(self, record) -> dict:
        row = dict(record)
        row["properties"] = self._python_properties(row.get("properties"))
        return row

    def set_fact_verification(
        self,
        fact_id: str,
        brain_id: str,
        *,
        kind: Literal["relationship", "node"],
        properties: dict,
        history_entry: object | None = None,
    ) -> Optional[dict]:
        from src.core.verification.facts import serialize_history_entry

        appended = serialize_history_entry(history_entry)
        params = {
            "uuid": fact_id,
            "verification_state": properties.get("verification_state"),
            "verified_by": properties.get("verified_by"),
            "verified_at": properties.get("verified_at"),
            "verification_source": properties.get("verification_source"),
            "verification_note": properties.get("verification_note"),
            "history_entry": appended,
            "verification_history": self._bind_property_value(
                properties.get("verification_history") or []
            ),
        }
        if appended:
            history_set = (
                "    t['verification_history'] = coalesce(t['verification_history'], []) "
                "+ [$history_entry]"
            )
        else:
            history_set = "    t['verification_history'] = $verification_history"
        set_clause = (
            "SET t['verification_state'] = $verification_state,\n"
            "    t['verified_by'] = $verified_by,\n"
            "    t['verified_at'] = $verified_at,\n"
            "    t['verification_source'] = $verification_source,\n"
            "    t['verification_note'] = $verification_note,\n"
            + history_set
        )
        if kind == "relationship":
            cypher_query = (
                "MATCH ()-[t]->() WHERE t['uuid'] = $uuid\n"
                + set_clause
                + "\nRETURN t['uuid'] AS uuid"
            )
        else:
            cypher_query = (
                "MATCH (t) WHERE t['uuid'] = $uuid\n"
                "AND any(label IN labels(t) WHERE toUpper(label) = 'EVENT')\n"
                + set_clause
                + "\nRETURN t['uuid'] AS uuid"
            )
        result = self._run_query(cypher_query, brain_id, params)
        if not result.records:
            return None
        return self.get_fact_record(fact_id, brain_id)

    def list_facts_by_verification(
        self,
        brain_id: str,
        *,
        state: Optional[str] = None,
        include_rejected: bool = False,
        limit: int = 50,
        skip: int = 0,
        interview_id: Optional[str] = None,
        topic_id: Optional[str] = None,
        entity_id: Optional[str] = None,
        source: Optional[str] = None,
        interview_chunk_ids: Optional[list[str]] = None,
        topic_chunk_ids: Optional[list[str]] = None,
        source_chunk_ids: Optional[list[str]] = None,
    ) -> tuple[list[dict], int]:
        from src.core.verification.facts import (
            normalize_listing_chunk_ids,
            normalize_listing_filter,
        )

        params = {
            "state": state,
            "include_rejected": bool(include_rejected),
            "skip": require_limit(skip, name="skip"),
            "limit": require_limit(limit),
            "interview_id": normalize_listing_filter(interview_id),
            "topic_id": normalize_listing_filter(topic_id),
            "entity_id": normalize_listing_filter(entity_id),
            "source": normalize_listing_filter(source),
            "interview_chunk_ids": normalize_listing_chunk_ids(interview_chunk_ids),
            "topic_chunk_ids": normalize_listing_chunk_ids(topic_chunk_ids),
            "source_chunk_ids": normalize_listing_chunk_ids(source_chunk_ids),
        }

        def cites(alias: str, param: str) -> str:
            return (
                f"(size(${param}) > 0 AND ("
                f"any(cid IN coalesce({alias}['source_chunk_ids'], []) "
                f"WHERE cid IN ${param}) "
                f"OR toString(coalesce({alias}['source_chunk_id'], '')) IN ${param} "
                f"OR ({alias}['source_chunk_ids'] IS :: STRING AND "
                f"any(cid IN ${param} WHERE {alias}['source_chunk_ids'] "
                f"CONTAINS ('\"' + cid + '\"')))"
                f"))"
            )

        rel_listing = (
            "AND ($interview_id IS NULL OR "
            "toString(coalesce(r['interview_id'], r['interviewId'], '')) = $interview_id "
            f"OR {cites('r', 'interview_chunk_ids')})\n"
            "AND ($topic_id IS NULL OR "
            "toString(coalesce(r['topic_id'], r['topicId'], '')) = $topic_id "
            f"OR {cites('r', 'topic_chunk_ids')})\n"
            "AND ($source IS NULL OR "
            "toString(coalesce(r['source_key'], r['source'], r['source_chunk_id'], '')) "
            f"= $source OR {cites('r', 'source_chunk_ids')})\n"
            "AND ($entity_id IS NULL OR a['uuid'] = $entity_id OR b['uuid'] = $entity_id "
            "OR toString(coalesce(r['entity_id'], '')) = $entity_id)\n"
        )
        node_listing = (
            "AND ($interview_id IS NULL OR "
            "toString(coalesce(n['interview_id'], n['interviewId'], '')) = $interview_id "
            f"OR {cites('n', 'interview_chunk_ids')})\n"
            "AND ($topic_id IS NULL OR "
            "toString(coalesce(n['topic_id'], n['topicId'], '')) = $topic_id "
            f"OR {cites('n', 'topic_chunk_ids')})\n"
            "AND ($source IS NULL OR "
            "toString(coalesce(n['source_key'], n['source'], n['source_chunk_id'], '')) "
            f"= $source OR {cites('n', 'source_chunk_ids')})\n"
            "AND ($entity_id IS NULL OR n['uuid'] = $entity_id "
            "OR toString(coalesce(n['entity_id'], '')) = $entity_id)\n"
        )
        inner = (
            "MATCH (a)-[r]->(b)\n"
            "WHERE type(r) <> 'HUB_BRIDGE'\n"
            "AND ($state IS NULL OR coalesce(r['verification_state'], 'unverified') = $state)\n"
            "AND ($include_rejected OR coalesce(r['verification_state'], 'unverified') <> 'rejected')\n"
            + rel_listing
            + "RETURN 'relationship' AS kind,\n"
            "       r['uuid'] AS uuid,\n"
            "       type(r) AS name,\n"
            "       coalesce(r['description'], '') AS description,\n"
            "       properties(r) AS properties,\n"
            "       a['uuid'] AS subject_uuid,\n"
            "       a['name'] AS subject_name,\n"
            "       labels(a) AS subject_labels,\n"
            "       b['uuid'] AS object_uuid,\n"
            "       b['name'] AS object_name,\n"
            "       labels(b) AS object_labels,\n"
            "       [] AS labels\n"
            "UNION ALL\n"
            "MATCH (n)\n"
            "WHERE any(label IN labels(n) WHERE toUpper(label) = 'EVENT')\n"
            "AND ($state IS NULL OR coalesce(n['verification_state'], 'unverified') = $state)\n"
            "AND ($include_rejected OR coalesce(n['verification_state'], 'unverified') <> 'rejected')\n"
            + node_listing
            + "RETURN 'node' AS kind,\n"
            "       n['uuid'] AS uuid,\n"
            "       n['name'] AS name,\n"
            "       coalesce(n['description'], '') AS description,\n"
            "       properties(n) AS properties,\n"
            "       null AS subject_uuid,\n"
            "       null AS subject_name,\n"
            "       [] AS subject_labels,\n"
            "       null AS object_uuid,\n"
            "       null AS object_name,\n"
            "       [] AS object_labels,\n"
            "       labels(n) AS labels"
        )
        list_query = (
            "CALL {\n"
            + inner
            + "\n}\n"
            "RETURN kind, uuid, name, description, properties, "
            "subject_uuid, subject_name, subject_labels, "
            "object_uuid, object_name, object_labels, labels\n"
            "ORDER BY uuid\n"
            "SKIP $skip\n"
            "LIMIT $limit"
        )
        count_query = "CALL {\n" + inner + "\n}\nRETURN count(*) AS total"
        result = self._run_query(list_query, brain_id, params)
        count_result = self._run_query(count_query, brain_id, params, ensure=False)
        total = 0
        if count_result and count_result.records:
            total = count_result.records[0].get("total") or 0
        rows = []
        for record in result.records:
            rows.append(self._fact_row_from_record(record))
        return rows, int(total)


    def page_nodes(self, brain_id: str, *, limit: int, offset: int) -> list[Node]:
        if limit <= 0:
            return []
        result = self._run_query(
            """
            MATCH (n)
            WHERE n.uuid IS NOT NULL
            RETURN n.uuid AS uuid, n.name AS name, labels(n) AS labels,
                   n.description AS description, n.happened_at AS happened_at,
                   n.polarity AS polarity, n.last_updated AS last_updated,
                   n.observations AS observations, n.metadata AS metadata,
                   properties(n) AS properties
            ORDER BY n.uuid
            SKIP $offset LIMIT $limit
            """,
            brain_id,
            {"offset": offset, "limit": limit},
        )
        return [self._node_from_stored_fields(record) for record in result.records]

    def page_relationships(self, brain_id: str, *, limit: int, offset: int) -> list[dict]:
        from src.lib.graph_records import relationship_from_parts

        if limit <= 0:
            return []
        result = self._run_query(
            """
            MATCH (a)-[r]->(b)
            RETURN r.uuid AS uuid, type(r) AS name, a.uuid AS source_uuid,
                   b.uuid AS target_uuid, r.description AS description,
                   r.flow_key AS flow_key, properties(r) AS properties
            ORDER BY r.uuid
            SKIP $offset LIMIT $limit
            """,
            brain_id,
            {"offset": offset, "limit": limit},
        )
        relationships = []
        for record in result.records:
            relationships.append(
                relationship_from_parts(
                    uuid=record["uuid"],
                    name=record["name"],
                    source_uuid=record["source_uuid"],
                    target_uuid=record["target_uuid"],
                    description=record["description"],
                    flow_key=record["flow_key"],
                    properties=dict(record["properties"] or {}),
                )
            )
        return relationships


_neo4j_client = Neo4jClient()
