from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

_WRITE_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|replace|vacuum|pragma)\b",
    re.I,
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _fts_tokens(query: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(query or "") if tok]


def _fts_match_query(query: str) -> str:
    tokens = _fts_tokens(query)
    if not tokens:
        return ""
    parts = []
    for tok in tokens:
        if tok.isdigit():
            parts.append(tok)
        else:
            parts.append(f'"{tok}" OR {tok}*')
    return " OR ".join(f"({part})" for part in parts)


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


class DocumentLog:
    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.n_docs = 0
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE documents (
                seq INTEGER PRIMARY KEY,
                id TEXT NOT NULL,
                statement_id TEXT,
                title TEXT,
                text TEXT,
                clause_id TEXT,
                version TEXT,
                valid_from TEXT,
                valid_to TEXT,
                source_url TEXT
            );
            CREATE VIRTUAL TABLE documents_fts USING fts5(
                title, text, id, statement_id,
                content='documents',
                content_rowid='seq'
            );
            CREATE TRIGGER documents_ai AFTER INSERT ON documents BEGIN
                INSERT INTO documents_fts(rowid, title, text, id, statement_id)
                VALUES (new.seq, new.title, new.text, new.id, new.statement_id);
            END;
            """
        )

    def ingest(self, docs: list[dict[str, Any]]) -> dict[str, Any]:
        rows = []
        for index, doc in enumerate(docs, start=1):
            rows.append(
                (
                    index,
                    str(doc.get("id") or ""),
                    str(doc.get("statement_id") or doc.get("id") or ""),
                    str(doc.get("title") or ""),
                    str(doc.get("text") or ""),
                    str(doc.get("clause_id") or ""),
                    str(doc.get("version") or ""),
                    str(doc.get("valid_from") or ""),
                    str(doc.get("valid_to") or ""),
                    str(doc.get("source_url") or ""),
                )
            )
        self.conn.executemany(
            """
            INSERT INTO documents (
                seq, id, statement_id, title, text, clause_id, version,
                valid_from, valid_to, source_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        self.n_docs = len(rows)
        return {"docs": self.n_docs}

    def describe(self) -> dict[str, Any]:
        columns = [
            str(row[1])
            for row in self.conn.execute("PRAGMA table_info(documents)").fetchall()
        ]
        sample = [
            dict(row)
            for row in self.conn.execute(
                "SELECT id, statement_id, title, clause_id, version, "
                "valid_from, valid_to FROM documents ORDER BY seq LIMIT 5"
            ).fetchall()
        ]
        return {
            "tables": ["documents", "documents_fts"],
            "documents_columns": columns,
            "n_docs": self.n_docs,
            "sample": sample,
            "fts": "documents_fts MATCH ? over title, text, id, statement_id",
            "readonly": True,
        }

    def search(self, query: str, *, limit: int = 8) -> list[dict[str, Any]]:
        needle = (query or "").strip()
        if not needle:
            return []
        limit = max(1, min(int(limit), 50))
        match = _fts_match_query(needle)
        rows: list[Any] = []
        if match:
            try:
                rows = self.conn.execute(
                    """
                    SELECT d.id, d.statement_id, d.title, d.text, d.clause_id,
                           d.version, d.valid_from, d.valid_to,
                           bm25(documents_fts) AS rank
                    FROM documents_fts
                    JOIN documents d ON d.seq = documents_fts.rowid
                    WHERE documents_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (match, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
        if not rows:
            tokens = _fts_tokens(needle) or [needle]
            clauses = []
            params: list[Any] = []
            for tok in tokens:
                like = f"%{tok}%"
                clauses.append("(title LIKE ? OR text LIKE ? OR id LIKE ? OR statement_id LIKE ?)")
                params.extend([like, like, like, like])
            params.append(limit)
            rows = self.conn.execute(
                f"""
                SELECT id, statement_id, title, text, clause_id, version,
                       valid_from, valid_to, 0.0 AS rank
                FROM documents
                WHERE {" OR ".join(clauses)}
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def query(self, sql: str, *, max_rows: int = 50) -> dict[str, Any]:
        statement = (sql or "").strip().rstrip(";")
        if not statement:
            return {"error": "empty sql", "rows": []}
        lowered = statement.lower()
        first = lowered.split(None, 1)[0] if lowered else ""
        if first not in {"select", "with"}:
            return {"error": "only SELECT/WITH is allowed", "rows": []}
        if _WRITE_RE.search(lowered):
            return {"error": "write/pragma SQL is not allowed", "rows": []}
        limit = max(1, min(int(max_rows), 200))
        try:
            cursor = self.conn.execute(statement)
            columns = [item[0] for item in cursor.description or []]
            fetched = cursor.fetchmany(limit + 1)
        except sqlite3.Error as exc:
            return {"error": str(exc), "rows": []}
        truncated = len(fetched) > limit
        rows = [dict(zip(columns, row)) for row in fetched[:limit]]
        return {
            "columns": columns,
            "rows": rows,
            "n": len(rows),
            "truncated": truncated,
        }


def clip_tool_payload(payload: Any, max_chars: int) -> str:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)] + "…"
