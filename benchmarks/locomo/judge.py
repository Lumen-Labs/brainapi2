from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from locomo.config import Settings
from bench_llm import make_chat_client
from locomo.prompts import JUDGE_PROTOCOL_STRICT, build_judge_messages


@dataclass
class JudgeResult:
    correct: bool
    reason: str
    raw: str
    model: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


def _make_openai_client(settings: Settings) -> Any:
    return make_chat_client(settings, role="judge")


def _correct_from_payload(data: dict[str, Any]) -> tuple[bool, str] | None:
    reason = str(data.get("reason") or data.get("reasoning") or "")
    if "label" in data:
        label = str(data.get("label") or "").strip().upper()
        if label == "CORRECT":
            return True, reason
        if label == "WRONG":
            return False, reason
    if "correct" in data:
        return bool(data.get("correct")), reason
    return None


def _parse_judge_payload(raw: str) -> tuple[bool, str]:
    text = raw.strip()
    try:
        data = json.loads(text)
        parsed = _correct_from_payload(data) if isinstance(data, dict) else None
        if parsed is not None:
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                parsed = (
                    _correct_from_payload(data) if isinstance(data, dict) else None
                )
                if parsed is not None:
                    return parsed
            except json.JSONDecodeError:
                pass
    lowered = text.lower()
    if '"correct": true' in lowered or "correct: true" in lowered:
        return True, text
    if '"label": "correct"' in lowered:
        return True, text
    if '"correct": false' in lowered or "correct: false" in lowered:
        return False, text
    if '"label": "wrong"' in lowered:
        return False, text
    return False, f"unparseable judge output: {text[:200]}"


def judge_answer(
    settings: Settings,
    question: str,
    gold: str,
    prediction: str,
    *,
    model: str | None = None,
    adversarial: bool = False,
    protocol: str = JUDGE_PROTOCOL_STRICT,
    category: int | None = None,
) -> JudgeResult:
    client = _make_openai_client(settings)
    model_name = model or settings.judge_model
    messages = build_judge_messages(
        question,
        gold,
        prediction,
        adversarial=adversarial,
        protocol=protocol,
        category=category,
    )
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0,
        response_format={"type": "json_object"},
    )
    latency_ms = (time.perf_counter() - started) * 1000
    raw = (response.choices[0].message.content or "").strip()
    correct, reason = _parse_judge_payload(raw)
    usage = response.usage
    return JudgeResult(
        correct=correct,
        reason=reason,
        raw=raw,
        model=getattr(response, "model", None) or model_name,
        latency_ms=latency_ms,
        prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
        completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        total_tokens=getattr(usage, "total_tokens", None) if usage else None,
    )
