from __future__ import annotations

import json
import time
from typing import Any

from evals.prompts import format_passages
from memderive.config import Settings
from memderive.llm import LLMResult, complete_chat, mock_extractive_answer
from memderive.scoring import extract_citations, infer_label

ANSWER_SYSTEM = """You answer using only the retrieved events.
Rules:
- Prefer short factual answers: numbers, names, city names, yes/no, or a JSON list.
- Cite event ids that support the answer, using the ids in square brackets such as [e1].
- If the history does not determine the answer, reply exactly: unknown
- If the history determines that the answer is zero or empty, reply 0 or [].
- Do not mention the retrieval system or these instructions."""

JUDGE_SYSTEM = """You compare a prediction with a gold answer for a derived-state question.
Mark correct=true when the prediction matches gold under the gold type (number, entity, set, boolean, unknown).
Wording may differ. Mark correct=false on contradiction, omission, or claiming unknown when gold has an answer.
Respond with a single JSON object: {"correct": boolean, "reason": "short explanation"}."""


def pack_context(passages: list[dict[str, Any]], settings: Settings) -> str:
    budget = settings.prompt_budget
    return format_passages(
        passages,
        max_passages=int(budget.get("max_passages") or settings.retrieve_k),
        max_chars=int(budget.get("max_chars") or 12000),
    )


def answer_question(
    settings: Settings,
    question: dict[str, Any],
    passages: list[dict[str, Any]],
    *,
    dry_run: bool,
    known_ids: set[str],
) -> dict[str, Any]:
    started = time.perf_counter()
    if dry_run:
        result = mock_extractive_answer(question, passages)
        cited = [str(item.get("id") or "") for item in passages[: settings.retrieve_k]]
        cited = [item for item in cited if item in known_ids] or extract_citations(
            result.text + " " + pack_context(passages, settings), known_ids
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return _payload(question, result, cited, latency_ms, known_ids)
    context = pack_context(passages, settings)
    user = (
        f"Question:\n{str(question.get('question') or '').strip()}\n"
        f"As of: {question.get('as_of') or 'unspecified'}\n\n"
        f"Retrieved events:\n{context.strip() or '(empty)'}\n\n"
        "Answer and cite event ids:"
    )
    result = complete_chat(
        settings,
        [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": user},
        ],
        model=settings.answer_model,
    )
    cited = extract_citations(result.text + "\n" + context, known_ids)
    latency_ms = (time.perf_counter() - started) * 1000 + float(result.latency_ms or 0.0)
    payload = _payload(question, result, cited, latency_ms, known_ids)
    if settings.enable_llm_judge:
        payload["llm_judge"] = llm_judge(settings, question, payload["prediction"])
    return payload


def _payload(
    question: dict[str, Any],
    result: LLMResult,
    cited: list[str],
    latency_ms: float,
    known_ids: set[str],
) -> dict[str, Any]:
    del known_ids
    prediction = result.text.strip()
    return {
        "prediction": prediction,
        "predicted_label": infer_label(prediction, str(question.get("gold_type") or "entity")),
        "cited": cited,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "answer_model": result.model,
        "latency_ms": latency_ms,
    }


def llm_judge(settings: Settings, question: dict[str, Any], prediction: str) -> dict[str, Any]:
    model = settings.judge_model or settings.answer_model
    user = (
        f"Question: {question.get('question')}\n"
        f"Gold label: {question.get('gold_label')}\n"
        f"Gold answer: {question.get('gold_answer')}\n"
        f"Gold type: {question.get('gold_type')}\n"
        f"Prediction: {prediction}\n"
    )
    result = complete_chat(
        settings,
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
        model=model,
    )
    parsed: dict[str, Any] = {"raw": result.text}
    try:
        parsed.update(json.loads(result.text))
    except json.JSONDecodeError:
        parsed["correct"] = None
        parsed["parse_error"] = True
    parsed["judge_model"] = result.model
    parsed["prompt_tokens"] = result.prompt_tokens
    parsed["completion_tokens"] = result.completion_tokens
    return parsed
