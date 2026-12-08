from __future__ import annotations

import sqlite3
from typing import Any

from memderive.mock_world import events_as_of


class EventLog:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE events (id TEXT PRIMARY KEY, t TEXT NOT NULL, text TEXT NOT NULL)"
        )
        self.conn.execute(
            "CREATE VIRTUAL TABLE events_fts USING fts5(id, text, content='events', content_rowid='rowid')"
        )
        self.conn.execute(
            "CREATE TRIGGER events_ai AFTER INSERT ON events BEGIN "
            "INSERT INTO events_fts(rowid, id, text) VALUES (new.rowid, new.id, new.text); "
            "END;"
        )
        self.known_ids: set[str] = set()

    def ingest(self, events: list[dict[str, Any]]) -> None:
        rows = [
            (str(event["id"]).lower(), str(event.get("t") or ""), str(event.get("text") or ""))
            for event in events
        ]
        self.conn.executemany("INSERT OR REPLACE INTO events(id, t, text) VALUES (?, ?, ?)", rows)
        self.known_ids.update(row[0] for row in rows)
        self.conn.commit()

    def fts(self, query: str, *, as_of: str | None, k: int) -> list[dict[str, Any]]:
        terms = [
            "".join(ch for ch in tok.lower() if ch.isalnum())
            for tok in query.replace("?", " ").split()
        ]
        terms = [tok for tok in terms if len(tok) > 2]
        match = " OR ".join(terms) if terms else "mira"
        sql = (
            "SELECT events.id, events.t, events.text, bm25(events_fts) AS rank "
            "FROM events_fts JOIN events ON events.rowid = events_fts.rowid "
            "WHERE events_fts MATCH ? "
        )
        params: list[Any] = [match]
        if as_of:
            sql += "AND events.t <= ? "
            params.append(as_of)
        sql += "ORDER BY rank LIMIT ?"
        params.append(int(k))
        try:
            cur = self.conn.execute(sql, params)
        except sqlite3.OperationalError:
            return self.sql_filter(as_of=as_of, k=k, like=query)
        return [dict(row) for row in cur.fetchall()]

    def sql_filter(self, *, as_of: str | None, k: int, like: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT id, t, text FROM events WHERE 1=1 "
        params: list[Any] = []
        if as_of:
            sql += "AND t <= ? "
            params.append(as_of)
        if like:
            sql += "AND lower(text) LIKE ? "
            params.append(f"%{like.lower()[:40]}%")
        sql += "ORDER BY t DESC LIMIT ?"
        params.append(int(k))
        cur = self.conn.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]

    def get(self, event_id: str) -> dict[str, Any] | None:
        cur = self.conn.execute(
            "SELECT id, t, text FROM events WHERE id = ?", (event_id.lower(),)
        )
        row = cur.fetchone()
        return dict(row) if row else None


def scripted_agentic_search(
    log: EventLog,
    question: dict[str, Any],
    *,
    k: int,
) -> list[dict[str, Any]]:
    as_of = question.get("as_of")
    qtext = str(question.get("question") or "")
    hits = log.fts(qtext, as_of=as_of, k=k)
    if len(hits) < k:
        seen = {row["id"] for row in hits}
        for row in log.sql_filter(as_of=as_of, k=k):
            if row["id"] in seen:
                continue
            hits.append(row)
            seen.add(row["id"])
            if len(hits) >= k:
                break
    return hits[:k]


def passages_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for event in events:
        out.append(
            {
                "id": event["id"],
                "source_id": event["id"],
                "title": event["id"],
                "text": f"[{event['id']} {event.get('t')}] {event.get('text')}",
                "valid_from": event.get("t"),
                "source_timestamp": event.get("t"),
            }
        )
    return out


def world_event_log(world: dict[str, Any], *, as_of: str | None = None) -> EventLog:
    log = EventLog()
    log.ingest(events_as_of(world, as_of))
    return log
