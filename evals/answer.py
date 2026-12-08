from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evals.config import Settings
from evals.llm import complete
from evals.prompts import build_answer_messages, format_passages


@dataclass
class AnswerResult:
    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    calls: int


def pack_context(passages: list[dict[str, Any]], settings: Settings) -> str:
    budget = settings.prompt_budget
    return format_passages(
        passages,
        max_passages=int(budget["max_passages"]),
        max_chars=int(budget["max_chars"]),
    )


def llm_answer(
    settings: Settings,
    question: str,
    passages: list[dict[str, Any]],
) -> AnswerResult:
    context = pack_context(passages, settings)
    messages = build_answer_messages(question, context)
    result = complete(settings, messages)
    return AnswerResult(
        text=result.text,
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        model=result.model,
        calls=1,
    )


def extractive_answer(question: dict[str, Any], passages: list[dict[str, Any]]) -> AnswerResult:
    from evals.baseline.tune import extractive_answer as extract

    text = extract(question, passages)
    return AnswerResult(
        text=text,
        latency_ms=0.0,
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        model="extractive",
        calls=0,
    )
