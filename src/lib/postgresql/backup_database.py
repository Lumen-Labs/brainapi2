from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, NamedTuple

import psycopg2
from psycopg2 import sql

from src.config import config
from src.lib.postgresql import _provisioning
from src.lib.postgresql._naming import brain_db_name


class PendingImport(NamedTuple):
    brain_id: str
    job_id: str
    created: bool


@contextmanager
def _maintenance() -> Iterator[psycopg2.extensions.cursor]:
    config.postgresql.validate_credentials()
    connection = psycopg2.connect(
        host=config.postgresql.host,
        port=config.postgresql.port,
        user=config.postgresql.username,
        password=config.postgresql.password,
        dbname=_provisioning._maintenance_dbname(),
        application_name="brainapi-backup",
    )
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            yield cursor
    finally:
        connection.close()


def _comment(cursor: psycopg2.extensions.cursor, brain_id: str, text: str | None) -> None:
    name = sql.Identifier(brain_db_name(brain_id))
    cursor.execute(sql.SQL("COMMENT ON DATABASE {} IS %s").format(name), (text,))


def database_exists(brain_id: str) -> bool:
    with _maintenance() as cursor:
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (brain_db_name(brain_id),))
        return cursor.fetchone() is not None


def begin_import(brain_id: str, job_id: str) -> PendingImport:
    name = brain_db_name(brain_id)
    with _maintenance() as cursor:
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
        created = cursor.fetchone() is None
        if created:
            cursor.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        state = "created" if created else "reused"
        _comment(
            cursor, brain_id, f"{_provisioning.IMPORT_MARK}{job_id}:{state}:{brain_id}"
        )
    return PendingImport(brain_id, job_id, created)


def finish_import(brain_id: str) -> None:
    with _maintenance() as cursor:
        _comment(cursor, brain_id, None)


def pending_imports() -> list[PendingImport]:
    found = []
    for comment in _provisioning.importing_databases().values():
        job_id, state, brain_id = comment.removeprefix(_provisioning.IMPORT_MARK).split(":")
        found.append(PendingImport(brain_id, job_id, state == "created"))
    return found


def drop_database(brain_id: str) -> bool:
    name = brain_db_name(brain_id)
    _provisioning.forget_database(name)
    try:
        with _maintenance() as cursor:
            cursor.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(name)))
    except psycopg2.errors.ObjectInUse:
        return False
    return True


def database_has_rows(connection: psycopg2.extensions.connection) -> bool:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT schemaname, tablename FROM pg_tables "
            "WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
        )
        for table in cursor.fetchall():
            cursor.execute(
                sql.SQL("SELECT EXISTS (SELECT 1 FROM {})").format(sql.Identifier(*table))
            )
            if cursor.fetchone()[0]:
                return True
    return False
