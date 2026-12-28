from __future__ import annotations

from typing import Any


def reader_memory_text(context: dict[str, Any] | None) -> str:
    payload = context or {}
    parts = [str(payload.get("text_context") or "").strip()]
    historical = payload.get("historical_context") or []
    if isinstance(historical, list):
        parts.extend(str(item).strip() for item in historical if str(item).strip())
    elif str(historical).strip():
        parts.append(str(historical).strip())
    return "\n".join(part for part in parts if part)


def count_reader_tokens(text: str) -> int:
    source = text or ""
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(source))
    except Exception:
        return max(0, (len(source) + 3) // 4)


def reader_tokens_from_context(context: dict[str, Any] | None) -> int:
    return count_reader_tokens(reader_memory_text(context))


def summarize_reader_tokens(values: list[float] | list[int]) -> dict[str, float | int | None]:
    nums = [float(value) for value in values]
    if not nums:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    ordered = sorted(nums)
    last = len(ordered) - 1
    mid = last / 2
    lo = int(mid)
    hi = min(last, lo + 1)
    frac = mid - lo
    p50 = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
    p95_index = min(last, int(round(0.95 * last)))
    return {
        "n": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": p50,
        "p95": ordered[p95_index],
    }
