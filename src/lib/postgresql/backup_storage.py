from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg2

from src.core.backups.storage import BrainExistsError
from src.lib.postgresql import backup_database
from src.lib.postgresql._naming import brain_db_name
from src.lib.postgresql.backup_database import database_exists, database_has_rows
from src.lib.postgresql.backup_reader import connect_brain, open_snapshot, prepare_connection
from src.lib.postgresql.backup_writer import LOAD_ORDER, PostgresLoader, build_vector_indexes

__all__ = ["LOAD_ORDER", "open_snapshot"]

NAME = "postgresql"
CONSISTENCY = "snapshot"
UNSUPPORTED_STREAMS: frozenset[str] = frozenset()


def name_in_use(brain_id: str) -> bool:
    from src.core.instances import data_adapter

    name = brain_db_name(brain_id)
    plain = name.removeprefix("brain_")
    if any(data_adapter.get_brain(name_key=key) for key in {brain_id, plain}) or any(
        brain_db_name(brain.name_key) == name and brain.name_key != plain
        for brain in data_adapter.get_brains_list()
    ):
        return True
    if not database_exists(brain_id):
        return False
    connection = connect_brain(brain_id)
    try:
        return database_has_rows(connection)
    finally:
        connection.close()


def begin_import(brain_id: str, job_id: str) -> backup_database.PendingImport:
    return backup_database.begin_import(brain_id, job_id)


def finish_import(brain_id: str) -> None:
    backup_database.finish_import(brain_id)


def forget_import(brain_id: str) -> None:
    pass


def pending_imports() -> list[backup_database.PendingImport]:
    return backup_database.pending_imports()


def create_brain(brain_id: str, settings: dict) -> None:
    from src.lib.postgresql.data import PostgreSQLDataClient

    data = PostgreSQLDataClient()
    try:
        data.create_brain(brain_id)
    except psycopg2.errors.UniqueViolation as error:
        raise BrainExistsError(brain_id) from error
    data.update_brain_settings(brain_id, conflict_detect=settings["conflict_detect"])


class _CommittingLoader(PostgresLoader):
    def load(self, stream: str, records) -> None:
        super().load(stream, records)
        self.connection.commit()


@contextmanager
def open_loader(brain_id: str, streams: set[str]) -> Iterator[PostgresLoader]:
    connection = connect_brain(brain_id)
    try:
        loader = _CommittingLoader(connection)
        loader.prepare(brain_id, streams)
        prepare_connection(connection)
        yield loader
    finally:
        connection.close()


def build_indexes(brain_id: str) -> None:
    from src.core.instances import graph_adapter
    from src.lib.postgresql.networkx_client import NetworkXGraphClient

    build_vector_indexes(brain_id)
    graph = NetworkXGraphClient()
    graph.rebuild_hub_bridge_index(brain_id)
    graph.rebuild_topic_index(brain_id)
    graph_adapter.graph._store.invalidate_brain(brain_id)
