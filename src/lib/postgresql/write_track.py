"""Track committed writes so the published brain revision can advance."""

from __future__ import annotations

import re
from typing import Any

_WRITE_SQL = re.compile(
    r"^\s*(INSERT|UPDATE|DELETE|TRUNCATE|ALTER|CREATE|DROP|COPY|GRANT|REVOKE)\b",
    re.IGNORECASE,
)


def sql_is_write(statement: Any) -> bool:
    text = statement if isinstance(statement, str) else str(statement or "")
    return bool(_WRITE_SQL.search(text))


class WriteTrackingCursor:
    def __init__(self, cursor: Any, owner: "WriteTrackingConnection") -> None:
        self._cursor = cursor
        self._owner = owner

    def execute(self, statement: Any, parameters: Any = None) -> Any:
        if sql_is_write(statement):
            self._owner.mark_dirty()
        if parameters is None:
            return self._cursor.execute(statement)
        return self._cursor.execute(statement, parameters)

    def executemany(self, statement: Any, parameters_list: Any) -> Any:
        if sql_is_write(statement):
            self._owner.mark_dirty()
        return self._cursor.executemany(statement, parameters_list)

    def __enter__(self) -> "WriteTrackingCursor":
        self._cursor.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> Any:
        return self._cursor.__exit__(exc_type, exc, tb)

    def __iter__(self):
        return iter(self._cursor)

    def execute_values(self, *args: Any, **kwargs: Any) -> Any:
        self._owner.mark_dirty()
        import psycopg2.extras

        return psycopg2.extras.execute_values(self._cursor, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class WriteTrackingConnection:
    def __init__(self, conn: Any, brain_id: str) -> None:
        self._conn = conn
        self._brain_id = brain_id
        self._dirty = False

    def mark_dirty(self) -> None:
        self._dirty = True

    def cursor(self, *args: Any, **kwargs: Any) -> WriteTrackingCursor:
        return WriteTrackingCursor(self._conn.cursor(*args, **kwargs), self)

    def commit(self) -> None:
        if self._dirty and self._brain_id:
            from src.core.read_replica.mode import is_read_only_replica
            from src.core.read_replica.revision import bump_revision_on_connection

            if not is_read_only_replica():
                bump_revision_on_connection(self._conn)
        self._conn.commit()
        self._dirty = False

    def rollback(self) -> None:
        self._dirty = False
        self._conn.rollback()

    def __enter__(self) -> "WriteTrackingConnection":
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> Any:
        return self._conn.__exit__(exc_type, exc, tb)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)
