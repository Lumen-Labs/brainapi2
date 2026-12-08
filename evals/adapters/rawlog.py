from __future__ import annotations

import json
import time
from typing import Any

from evals.adapters.base import QueryResult
from evals.answer import extractive_answer, pack_context
from evals.arms import RAWLOG
from evals.baseline.rawlog import DocumentLog, clip_tool_payload
from evals.config import Settings, PROMPT_BUDGET
from evals.llm import complete
from evals.metrics import pair_key
from evals.prompts import RAWLOG_SYSTEM


RAWLOG_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe",
            "description": "Inspect the immutable document log: tables, columns, counts, samples.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "FTS5 full-text search over document title and text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query",
            "description": "Run a read-only SELECT/WITH SQL statement against documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                },
                "required": ["sql"],
                "additionalProperties": False,
            },
        },
    },
]


class RawLogAdapter:
    name = RAWLOG

    def __init__(
        self,
        settings: Settings,
        *,
        answerer: str = "extractive",
        include_validity: bool = True,
    ) -> None:
        self.settings = settings
        self.answerer = answerer
        self.include_validity = include_validity
        self.log = DocumentLog()
        self.docs: list[dict[str, Any]] = []
        self.ingest_stats: dict[str, Any] = {}
        self.capabilities = {
            "as_of": False,
            "as_of_mode": "agentic_sql_over_raw_log",
            "conflict_pairs": True,
            "conflict_mode": "agentic_search",
            "pluggable": False,
            "status": "ready",
            "rawlog_max_steps": settings.rawlog_max_steps,
            "rawlog_max_sql_rows": settings.rawlog_max_sql_rows,
            "rawlog_max_tool_chars": settings.rawlog_max_tool_chars,
            "note": (
                "Hatchery-style agent over an immutable SQLite document log "
                "(FTS5 search + read-only SQL). Same answerer model and prompt "
                "budget as other arms. Step cap is EVAL_RAWLOG_MAX_STEPS."
            ),
        }

    def ingest(self, docs: list[dict[str, Any]]) -> dict[str, Any]:
        payload = list(docs)
        if not self.include_validity:
            stripped = []
            for doc in payload:
                row = dict(doc)
                for key in ("valid_from", "valid_to", "valid_at", "source_timestamp", "as_of_dates"):
                    row.pop(key, None)
                stripped.append(row)
            payload = stripped
        self.docs = payload
        started = time.perf_counter()
        stats = self.log.ingest(payload)
        elapsed = (time.perf_counter() - started) * 1000
        self.ingest_stats = {
            "docs": stats["docs"],
            "ingest_ms": elapsed,
            "store": "sqlite_fts5",
            "config": {
                "max_steps": self.settings.rawlog_max_steps,
                "max_sql_rows": self.settings.rawlog_max_sql_rows,
                "max_tool_chars": self.settings.rawlog_max_tool_chars,
                "include_validity": self.include_validity,
            },
        }
        return self.ingest_stats

    def query(self, question: dict[str, Any]) -> QueryResult:
        started = time.perf_counter()
        if self.answerer == "llm":
            return self._agent_query(question, started)
        return self._extractive_query(question, started)

    def _extractive_query(
        self, question: dict[str, Any], started: float
    ) -> QueryResult:
        retrieve_started = time.perf_counter()
        hits = self.log.search(
            str(question.get("question") or ""),
            limit=int(PROMPT_BUDGET["max_passages"]),
        )
        if not hits:
            fallback = self.log.query(
                "SELECT id, statement_id, title, text, clause_id, version, "
                "valid_from, valid_to FROM documents LIMIT 20",
                max_rows=int(PROMPT_BUDGET["max_passages"]),
            )
            hits = fallback.get("rows") or []
        if question.get("task") == "conflict_audit":
            sql_hits = self.log.query(
                "SELECT id, statement_id, title, text FROM documents LIMIT 80",
                max_rows=80,
            )
            hits = sql_hits.get("rows") or hits
        retrieve_ms = (time.perf_counter() - retrieve_started) * 1000
        passages = [_passage_from_row(row, index) for index, row in enumerate(hits)]
        if question.get("task") == "conflict_audit":
            pairs = _pairs_from_passages(passages)
            listed = ", ".join(f"{a} vs {b}" for a, b in pairs) or "none"
            result = extractive_answer(question, passages)
            text = result.text or f"Conflicting statement pairs: {listed}"
            answer = {
                "text": text,
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "calls": 0,
            }
        else:
            result = extractive_answer(question, passages)
            pairs = []
            answer = {
                "text": result.text,
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "calls": 0,
            }
        return QueryResult(
            answer=answer["text"],
            passages=passages,
            conflict_pairs=pairs,
            retrieve_ms=retrieve_ms,
            answer_ms=answer["latency_ms"],
            e2e_ms=(time.perf_counter() - started) * 1000,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            llm_calls=0,
            http_calls=0,
            raw={
                "as_of_mode": "agentic_sql_over_raw_log",
                "rawlog_mode": "extractive_fts5_shortcut",
                "packed_context": pack_context(passages, self.settings),
                "steps": 1,
            },
            notes=["as_of_mode=agentic_sql_over_raw_log", "extractive_fts5_shortcut"],
        )

    def _agent_query(self, question: dict[str, Any], started: float) -> QueryResult:
        max_steps = max(1, int(self.settings.rawlog_max_steps))
        max_chars = int(self.settings.rawlog_max_tool_chars or PROMPT_BUDGET["max_chars"])
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": RAWLOG_SYSTEM},
            {"role": "user", "content": str(question.get("question") or "")},
        ]
        passages: list[dict[str, Any]] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        calls = 0
        retrieve_ms = 0.0
        answer_ms = 0.0
        steps: list[dict[str, Any]] = []
        text = ""
        for step in range(max_steps):
            result = complete(
                self.settings,
                messages,
                tools=RAWLOG_TOOLS,
                max_tokens=int(PROMPT_BUDGET["max_answer_tokens"]),
            )
            calls += 1
            prompt_tokens += result.prompt_tokens
            completion_tokens += result.completion_tokens
            total_tokens += result.total_tokens
            answer_ms += result.latency_ms
            if result.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": result.text or "",
                        "tool_calls": result.tool_calls,
                    }
                )
                for call in result.tool_calls:
                    tool_started = time.perf_counter()
                    payload = self._run_tool(call)
                    retrieve_ms += (time.perf_counter() - tool_started) * 1000
                    clipped = clip_tool_payload(payload, max_chars)
                    if isinstance(payload, list):
                        for index, row in enumerate(payload):
                            if isinstance(row, dict):
                                passages.append(_passage_from_row(row, len(passages) + index))
                    elif isinstance(payload, dict):
                        for index, row in enumerate(payload.get("rows") or []):
                            if isinstance(row, dict):
                                passages.append(_passage_from_row(row, len(passages) + index))
                    steps.append(
                        {
                            "step": step + 1,
                            "tool": (call.get("function") or {}).get("name"),
                            "n_chars": len(clipped),
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(call.get("id") or ""),
                            "name": str((call.get("function") or {}).get("name") or ""),
                            "content": clipped,
                        }
                    )
                continue
            text = result.text
            steps.append({"step": step + 1, "tool": None, "final": True})
            break
        else:
            packed = pack_context(passages, self.settings)
            fallback = complete(
                self.settings,
                [
                    {"role": "system", "content": RAWLOG_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Question:\n{question.get('question')}\n\n"
                            f"Tool evidence:\n{packed or '(empty)'}\n\nAnswer:"
                        ),
                    },
                ],
            )
            calls += 1
            prompt_tokens += fallback.prompt_tokens
            completion_tokens += fallback.completion_tokens
            total_tokens += fallback.total_tokens
            answer_ms += fallback.latency_ms
            text = fallback.text
            steps.append({"step": max_steps, "tool": None, "forced_final": True})
        pairs: list[tuple[str, str]] = []
        if question.get("task") == "conflict_audit":
            pairs = _pairs_from_text_and_passages(text, passages)
        return QueryResult(
            answer=text,
            passages=passages[: int(PROMPT_BUDGET["max_passages"])],
            conflict_pairs=pairs,
            retrieve_ms=retrieve_ms,
            answer_ms=answer_ms,
            e2e_ms=(time.perf_counter() - started) * 1000,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            llm_calls=calls,
            http_calls=0,
            raw={
                "as_of_mode": "agentic_sql_over_raw_log",
                "rawlog_mode": "llm_tools",
                "steps": steps,
                "max_steps": max_steps,
                "packed_context": pack_context(passages, self.settings),
            },
            notes=["as_of_mode=agentic_sql_over_raw_log"],
        )

    def _run_tool(self, call: dict[str, Any]) -> Any:
        function = call.get("function") or {}
        name = str(function.get("name") or "")
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        if name == "describe":
            return self.log.describe()
        if name == "search":
            return self.log.search(
                str(arguments.get("query") or ""),
                limit=int(arguments.get("limit") or PROMPT_BUDGET["max_passages"]),
            )
        if name == "query":
            return self.log.query(
                str(arguments.get("sql") or ""),
                max_rows=self.settings.rawlog_max_sql_rows,
            )
        return {"error": f"unknown tool {name}"}


def _passage_from_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "id": str(row.get("id") or f"log-{index}"),
        "doc_id": str(row.get("id") or ""),
        "statement_id": str(row.get("statement_id") or row.get("id") or ""),
        "title": str(row.get("title") or ""),
        "text": str(row.get("text") or ""),
        "valid_from": row.get("valid_from"),
        "valid_to": row.get("valid_to"),
        "clause_id": row.get("clause_id"),
        "version": row.get("version"),
    }


def _pairs_from_passages(passages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    ids = []
    seen: set[str] = set()
    for passage in passages:
        sid = str(passage.get("statement_id") or passage.get("doc_id") or "")
        if sid and sid not in seen:
            seen.add(sid)
            ids.append(sid)
    id_set = set(ids)
    pairs: list[tuple[str, str]] = []
    for sid in ids:
        seed = f"{sid}-seed"
        if seed in id_set:
            pairs.append(pair_key(sid, seed))
    return pairs


def _pairs_from_text_and_passages(
    text: str, passages: list[dict[str, Any]]
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    blob = text.lower()
    ids = {
        str(passage.get("statement_id") or passage.get("doc_id") or "")
        for passage in passages
    }
    ids.discard("")
    listed = [sid for sid in ids if sid.lower() in blob]
    for i, left in enumerate(listed):
        for right in listed[i + 1 :]:
            key = (left, right) if left <= right else (right, left)
            found.append(key)
    return found or _pairs_from_passages(passages)
