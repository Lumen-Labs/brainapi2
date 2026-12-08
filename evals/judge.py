from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from evals.config import Settings
from evals.llm import complete
from evals.prompts import CONFLICT_JUDGE_SYSTEM, build_judge_messages


@dataclass
class JudgeResult:
    correct: bool
    reason: str
    raw: str
    model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _bool_from_object(data: Any, key: str) -> tuple[bool, str] | None:
    if not isinstance(data, dict):
        return None
    value = data.get(key)
    if not isinstance(value, bool):
        return None
    return value, str(data.get("reason") or "")


def _parse_bool_payload(raw: str, key: str) -> tuple[bool, str]:
    text = raw.strip()
    try:
        parsed = _bool_from_object(json.loads(text), key)
        if parsed is not None:
            return parsed
        return False, f"judge output missing boolean {key!r}"
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                parsed = _bool_from_object(json.loads(match.group(0)), key)
                if parsed is not None:
                    return parsed
            except json.JSONDecodeError:
                pass
    lowered = text.lower()
    if f'"{key}": true' in lowered or f"{key}: true" in lowered:
        return True, text
    if f'"{key}": false' in lowered or f"{key}: false" in lowered:
        return False, text
    return False, f"unparseable judge output: {text[:200]}"


def judge_answer(
    settings: Settings,
    question: str,
    gold: str,
    prediction: str,
) -> JudgeResult:
    messages = build_judge_messages(question, gold, prediction)
    result = complete(settings, messages, temperature=0, json_object=True)
    correct, reason = _parse_bool_payload(result.text, "correct")
    return JudgeResult(
        correct=correct,
        reason=reason,
        raw=result.text,
        model=result.model,
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
    )


def judge_conflict_pair(
    settings: Settings,
    left: str,
    right: str,
) -> JudgeResult:
    messages = [
        {"role": "system", "content": CONFLICT_JUDGE_SYSTEM},
        {
            "role": "user",
            "content": f"Statement A:\n{left}\n\nStatement B:\n{right}",
        },
    ]
    result = complete(settings, messages, temperature=0, json_object=True)
    correct, reason = _parse_bool_payload(result.text, "contradicts")
    return JudgeResult(
        correct=correct,
        reason=reason,
        raw=result.text,
        model=result.model,
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
    )
