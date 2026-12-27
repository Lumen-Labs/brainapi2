from __future__ import annotations

import json
from contextlib import contextmanager
from itertools import islice
from typing import Any, Iterator

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2 import sql

from src.config import config
from src.lib.postgresql._naming import brain_db_name
from src.lib.postgresql.backup_codec import (
    DOCUMENT_TABLES,
    VECTOR_OWNERS,
    encode_document,
    encode_edge,
    encode_node,
    encode_vector,
    reference_values,
    vector_record_id,
)
from src.lib.postgresql.vectors import _table_vector_dimension, vector_table_name

VECTOR_TABLES = {vector_table_name(store): store for store in VECTOR_OWNERS}
SPREADSHEET_DEFAULTS = {"content_hash": None, "cell_count": 0, "byte_size": 0}
SPREADSHEET_COLUMNS = {
    "spreadsheets": {"id", "filename", "sheets", "created_at", *SPREADSHEET_DEFAULTS},
    "spreadsheet_rows": {"workbook", "sheet", "row_number", "cells"},
}
TABLE_COLUMNS = {
    **{
        item.table: {"id", "document", *item.columns, *(["text"] if item.text else [])}
        for item in DOCUMENT_TABLES
    },
    "kg_nodes": {"uuid", "data"},
    "kg_relationships": {"uuid", "rel_type", "source_uuid", "target_uuid", "data"},
    **{table: {"id", "uuid", "embeddings", "metadata"} for table in VECTOR_TABLES},
    **SPREADSHEET_COLUMNS,
}
EXCLUDED_TABLES = {
    "kg_hub_bridges": "derived",
    "kg_topic_sessions": "derived",
    "explore_snapshots": "derived",
    "explore_memberships": "derived",
    "explore_state": "derived",
    "data_ingest_group_credits": "operational",
    "data_ingest_group_meters": "operational",
    "pipeline_documents": "operational",
    "data_conflict_scan_state": "operational",
}
ENGINE_STATE_TABLES = {"brain_read_state", "spreadsheet_schema"}
STREAM_KINDS = {
    **{item.stream: item.kind for item in DOCUMENT_TABLES},
    "nodes": "nodes",
    "edges": "edges",
    **{f"vectors.{store}": "vectors" for store in VECTOR_OWNERS},
    "spreadsheets": "documents",
    "spreadsheet_rows": "documents",
}


TABLES_QUERY = (
    "SELECT schemaname, tablename FROM pg_tables "
    "WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
)


class SnapshotChangedError(RuntimeError):
    pass


def connect_brain(brain_id: str) -> psycopg2.extensions.connection:
    config.postgresql.validate_credentials()
    return psycopg2.connect(
        host=config.postgresql.host,
        port=config.postgresql.port,
        user=config.postgresql.username,
        password=config.postgresql.password,
        dbname=brain_db_name(brain_id),
        application_name="brainapi-backup",
    )


def _batches(rows: Any, size: int) -> Iterator[list]:
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


class PostgresSnapshot:
    def __init__(self, connection: psycopg2.extensions.connection) -> None:
        self.connection = connection
        self.tables = self._list_tables()
        self.excluded: list[dict[str, Any]] = []
        self.dimensions: dict[str, int] = {}
        self._inspect()

    def _query(self, statement: Any, parameters: Any = None) -> list[tuple]:
        with self.connection.cursor() as cursor:
            cursor.execute(statement, parameters)
            return cursor.fetchall()

    def _list_tables(self) -> set[tuple[str, str]]:
        return set(self._query(TABLES_QUERY))

    def _count(self, *identifier: str) -> int:
        statement = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(*identifier))
        return self._query(statement)[0][0]

    def database_bytes(self) -> int:
        return int(self._query("SELECT pg_database_size(current_database())")[0][0])

    def _inspect(self) -> None:
        for schema, table in sorted(self.tables):
            if schema == "public" and table in ENGINE_STATE_TABLES:
                continue
            if schema == "public" and table in TABLE_COLUMNS:
                self._inspect_columns(table)
                continue
            known = EXCLUDED_TABLES.get(table) if schema == "public" else None
            if schema == "public" and table.startswith("vectors_"):
                known = "derived"
            count = self._count(schema, table)
            name = table if schema == "public" else f"{schema}.{table}"
            if count or not known:
                self.excluded.append(
                    {"name": name, "reason": known or "unsupported", "count": count}
                )
        for table, store in VECTOR_TABLES.items():
            if ("public", table) not in self.tables:
                continue
            with self.connection.cursor() as cursor:
                dimension = _table_vector_dimension(cursor, table)
            if dimension is not None:
                self.dimensions[store] = dimension
            empty = self._query(f"SELECT count(*) FROM {table} WHERE embeddings IS NULL")[0][0]
            if empty:
                self.excluded.append(
                    {
                        "name": f"{table} without an embedding",
                        "reason": "unsupported",
                        "count": empty,
                    }
                )

    def _columns(self, table: str) -> set[str]:
        return {
            row[0]
            for row in self._query(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = %s "
                "AND is_generated = 'NEVER'",
                (table,),
            )
        }

    def _inspect_columns(self, table: str) -> None:
        for column in sorted(self._columns(table) - TABLE_COLUMNS[table]):
            statement = sql.SQL("SELECT count({}) FROM {}").format(
                sql.Identifier(column), sql.Identifier(table)
            )
            self.excluded.append(
                {
                    "name": f"{table}.{column}",
                    "reason": "unsupported",
                    "count": self._query(statement)[0][0],
                }
            )

    def _stream(self, statement: str, size: int = 2000) -> Iterator[tuple]:
        with self.connection.cursor(name="brainapi_backup") as cursor:
            cursor.itersize = size
            cursor.execute(statement)
            yield from cursor

    def _documents(self, item: Any) -> Iterator[dict]:
        names = ["id", *(["text"] if item.text else []), *item.columns, "document"]
        kinds = {**item.columns, "document": "json"}
        fields = ", ".join(f"{n}::text" if kinds.get(n) == "json" else n for n in names)
        for row in self._stream(f"SELECT {fields} FROM {item.table}"):
            yield encode_document(item, dict(zip(names, row)))

    def _resolve(self, documents: list[str], stores: tuple[str, ...]) -> dict:
        numbers = {
            number
            for document in documents
            for _, number, _ in reference_values(json.loads(document))
        }
        resolved: dict[int, tuple[str, str]] = {}
        for store in stores:
            table = vector_table_name(store)
            if not numbers or ("public", table) not in self.tables:
                continue
            for row_id, uuid in self._query(
                f"SELECT id, uuid FROM {table} "
                "WHERE id = ANY(%s) AND embeddings IS NOT NULL",
                (list(numbers),),
            ):
                resolved.setdefault(row_id, (f"vectors.{store}", vector_record_id(row_id, uuid)))
        return resolved

    def _nodes(self) -> Iterator[dict]:
        for batch in _batches(self._stream("SELECT uuid, data::text FROM kg_nodes"), 1000):
            resolved = self._resolve([row[1] for row in batch], ("nodes",))
            for uuid, document in batch:
                yield encode_node(uuid, document, resolved)

    def _edges(self) -> Iterator[dict]:
        rows = self._stream(
            "SELECT uuid, rel_type, source_uuid, target_uuid, data::text FROM kg_relationships"
        )
        for batch in _batches(rows, 1000):
            resolved = self._resolve([row[4] for row in batch], ("relationships", "nodes"))
            for row in batch:
                yield encode_edge(row, resolved)

    def _vectors(self, store: str) -> Iterator[dict]:
        rows = self._stream(
            f"SELECT id, uuid, embeddings, metadata::text FROM {vector_table_name(store)} "
            "WHERE embeddings IS NOT NULL",
            500,
        )
        for row in rows:
            yield encode_vector(store, row)

    def _spreadsheets(self) -> Iterator[dict]:
        present = [name for name in SPREADSHEET_DEFAULTS if name in self._columns("spreadsheets")]
        rows = self._stream(
            "SELECT id::text, filename, sheets::text, created_at"
            f"{''.join(f', {name}' for name in present)} FROM spreadsheets"
        )
        for identity, filename, sheets, created_at, *values in rows:
            data = {
                "filename": filename,
                "sheets": json.loads(sheets),
                "created_at": created_at,
                **SPREADSHEET_DEFAULTS,
                **dict(zip(present, values)),
            }
            yield {"id": identity, "props": {"data": data}}

    def _spreadsheet_rows(self) -> Iterator[dict]:
        rows = self._stream(
            "SELECT workbook::text, sheet, row_number, cells::text FROM spreadsheet_rows"
        )
        for workbook, sheet, number, cells in rows:
            yield {"id": f"{workbook}/{sheet}/{number}", "props": {"data": json.loads(cells)}}

    def streams(self) -> dict[str, tuple[str, Any]]:
        sources = {
            **{
                item.table: (item.stream, lambda item=item: self._documents(item))
                for item in DOCUMENT_TABLES
            },
            "kg_nodes": ("nodes", self._nodes),
            "kg_relationships": ("edges", self._edges),
            **{
                table: (f"vectors.{store}", lambda store=store: self._vectors(store))
                for table, store in VECTOR_TABLES.items()
                if store in self.dimensions
            },
            "spreadsheets": ("spreadsheets", self._spreadsheets),
            "spreadsheet_rows": ("spreadsheet_rows", self._spreadsheet_rows),
        }
        return {
            name: (STREAM_KINDS[name], rows)
            for table, (name, rows) in sources.items()
            if ("public", table) in self.tables
        }


def prepare_connection(connection: psycopg2.extensions.connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute("SET LOCAL TIME ZONE 'UTC'")
        cursor.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        if cursor.fetchone():
            register_vector(connection)


def _begin_snapshot(connection: psycopg2.extensions.connection) -> PostgresSnapshot | None:
    with connection.cursor() as cursor:
        cursor.execute(TABLES_QUERY)
        tables = cursor.fetchall()
    connection.rollback()
    try:
        with connection.cursor() as cursor:
            if tables:
                names = sql.SQL(", ").join(sql.Identifier(*name) for name in tables)
                cursor.execute(sql.SQL("LOCK TABLE {} IN ACCESS SHARE MODE").format(names))
        prepare_connection(connection)
        snapshot = PostgresSnapshot(connection)
    except psycopg2.errors.UndefinedTable:
        connection.rollback()
        return None
    if snapshot.tables != set(tables):
        connection.rollback()
        return None
    return snapshot


@contextmanager
def open_snapshot(brain_id: str, attempts: int = 3) -> Iterator[PostgresSnapshot]:
    connection = connect_brain(brain_id)
    try:
        connection.set_session(isolation_level="REPEATABLE READ", readonly=True)
        for _ in range(attempts):
            if snapshot := _begin_snapshot(connection):
                break
        else:
            raise SnapshotChangedError("the brain's tables kept changing during the export")
        yield snapshot
    finally:
        connection.close()
