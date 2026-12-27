from __future__ import annotations

from typing import Any, Iterable

import psycopg2
import psycopg2.extras

from src.lib.postgresql.backup_codec import (
    DOCUMENT_TABLES,
    decode_document,
    decode_edge,
    decode_node,
    decode_vector,
    dump_json,
)
from src.lib.postgresql.backup_reader import (
    SPREADSHEET_DEFAULTS,
    STREAM_KINDS,
    VECTOR_TABLES,
    connect_brain,
)
from src.lib.postgresql.data import PostgreSQLDataClient
from src.lib.postgresql.graph_store import PostgreSQLGraphStore
from src.lib.postgresql.vectors import (
    PostgreSQLVectorStoreClient,
    _table_vector_dimension,
    _vector_index_ddl,
    vector_table_name,
)

VECTOR_INDEX_SUFFIXES = ("embeddings", "embeddings_halfvec")


class PostgresLoader:
    def __init__(self, connection: psycopg2.extensions.connection) -> None:
        self.connection = connection

    def prepare(self, brain_id: str, streams: set[str]) -> None:
        PostgreSQLDataClient()._ensure_brain_schema(brain_id)
        PostgreSQLGraphStore()._ensure_brain_schema(brain_id)
        vectors = PostgreSQLVectorStoreClient()
        with self.connection.cursor() as cursor:
            for table, store in VECTOR_TABLES.items():
                if f"vectors.{store}" in streams:
                    vectors._ensure_store(store, brain_id)
                    for suffix in VECTOR_INDEX_SUFFIXES:
                        cursor.execute(f"DROP INDEX IF EXISTS idx_{table}_{suffix}")
            if "spreadsheets" in streams:
                from src.services.api.routes.spreadsheets import SCHEMA

                cursor.execute(SCHEMA)
        self.connection.commit()

    def _insert(self, table: str, columns: dict[str, str], rows: Any, size: int = 1000) -> None:
        names = ", ".join(columns)
        template = "(" + ", ".join(f"%s{cast}" for cast in columns.values()) + ")"
        with self.connection.cursor() as cursor:
            psycopg2.extras.execute_values(
                cursor,
                f"INSERT INTO {table} ({names}) VALUES %s",
                rows,
                template=template,
                page_size=size,
            )

    def load(self, stream: str, records: Iterable[dict]) -> None:
        if stream not in STREAM_KINDS:
            raise ValueError(f"unknown stream {stream}")
        for item in DOCUMENT_TABLES:
            if item.stream != stream:
                continue
            casts = {"json": "::jsonb", "text[]": "::text[]"}
            columns = {
                "id": "",
                **({"text": ""} if item.text else {}),
                **{name: casts.get(kind, "") for name, kind in item.columns.items()},
                "document": "::jsonb",
            }
            rows = (decode_document(item, record) for record in records)
            values = (tuple(row[name] for name in columns) for row in rows)
            return self._insert(item.table, columns, values)
        if stream == "nodes":
            return self._insert(
                "kg_nodes", {"uuid": "", "data": "::jsonb"}, map(decode_node, records)
            )
        if stream == "edges":
            columns = {
                "uuid": "",
                "rel_type": "",
                "source_uuid": "",
                "target_uuid": "",
                "data": "::jsonb",
            }
            return self._insert("kg_relationships", columns, map(decode_edge, records))
        if stream == "spreadsheets":
            columns = {
                "id": "::uuid",
                "filename": "",
                "sheets": "::jsonb",
                "created_at": "::timestamptz",
                **dict.fromkeys(SPREADSHEET_DEFAULTS, ""),
            }
            return self._insert(stream, columns, map(_spreadsheet, records))
        if stream == "spreadsheet_rows":
            columns = {"workbook": "::uuid", "sheet": "", "row_number": "", "cells": "::jsonb"}
            return self._insert(stream, columns, map(_spreadsheet_row, records))
        columns = {"id": "", "uuid": "", "embeddings": "::vector", "metadata": "::jsonb"}
        table = vector_table_name(stream.removeprefix("vectors."))
        return self._insert(table, columns, map(decode_vector, records), 200)


def _spreadsheet(record: dict) -> tuple:
    data = record["props"]["data"]
    return (
        record["id"],
        data["filename"],
        dump_json(data["sheets"]),
        data["created_at"],
        *(data.get(name, default) for name, default in SPREADSHEET_DEFAULTS.items()),
    )


def _spreadsheet_row(record: dict) -> tuple:
    workbook, sheet, number = record["id"].split("/")
    return workbook, int(sheet), int(number), dump_json(record["props"]["data"])


LOAD_ORDER = sorted(STREAM_KINDS, key=lambda name: (name == "spreadsheet_rows", name))


def build_vector_indexes(brain_id: str) -> None:
    connection = connect_brain(brain_id)
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            for table in VECTOR_TABLES:
                dimension = _table_vector_dimension(cursor, table)
                statement = _vector_index_ddl(table, dimension) if dimension else ""
                if statement:
                    cursor.execute(statement)
            cursor.execute("ANALYZE")
    finally:
        connection.close()
