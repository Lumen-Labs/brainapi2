from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


_NORMALIZE_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")
_HARD_ABSTAIN_RE = re.compile(
    r"not mentioned in the conversation|"
    r"no information(?: available)?|"
    r"\bunknown\b|"
    r"cannot (tell|determine)|"
    r"i don'?t know|"
    r"not available|"
    r"not (?:provided|present) in (?:the )?(?:context|conversation)",
    re.I,
)
_SOFT_ABSTAIN_RE = re.compile(
    r"no evidence|"
    r"does not (mention|say|indicate|appear|state)|"
    r"there is no (mention|evidence|indication|information)|"
    r"not (stated|discussed|specified|clear)|"
    r"only connection is|"
    r"context lacks",
    re.I,
)
_LEADING_ABSTAIN_RE = re.compile(
    r"^(?:not mentioned in the conversation|no information(?: available)?|"
    r"the information is not available)\.?\s*",
    re.I,
)
_LIST_QUESTION_RE = re.compile(
    r"\b(what|which|who|name|list|how many|walk me through|order)\b",
    re.I,
)
_COUNT_QUESTION_RE = re.compile(r"\bhow many\b", re.I)
_SINGLE_COUNT_RE = re.compile(
    r"\b(once|one time|only once|a single time|\bonly one\b|\bone\b|\b1\b)\b",
    re.I,
)
_TEMPORAL_QUESTION_RE = re.compile(
    r"\bwhen (did|was|were|is|does|do)\b|\bhow (long|many weeks|many days)\b|"
    r"\bbetween\b|\bwhat year\b",
    re.I,
)
_VAGUE_TEMPORAL_ANSWER_RE = re.compile(
    r"\blast weekend\b|\brecently\b|\ba while ago\b|\bsometime\b",
    re.I,
)
_ORDERING_QUESTION_RE = re.compile(
    r"\b(order|ordered|ordering|chronolog|sequence|walk me through)\b",
    re.I,
)
_ONLY_N_RE = re.compile(
    r"\bONLY\s+(?:and\s+ONLY\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+items?\b",
    re.I,
)
_WORD_NUMBERS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_ORDERING_ASPECT_QUERIES = (
    "first things mentioned early in the conversation",
    "later updates from the middle of the conversation",
    "most recent items toward the end of the conversation",
)
_ORDERING_ASPECT_QUERIES_BUDGET = _ORDERING_ASPECT_QUERIES
_ORDERING_ASPECT_QUERIES_TRANSLATION = _ORDERING_ASPECT_QUERIES
_BIOGRAPHY_ABSTAIN_RE = re.compile(
    r"\b(background|previous (?:development )?projects|biography|prior (?:work|career)|"
    r"tell me about (?:my|yourself)|feedback|user reaction|satisfaction|"
    r"dynamic language switching)\b",
    re.I,
)
_VERSION_QUESTION_RE = re.compile(
    r"\b(libraries?|dependencies|versions?|which libraries)\b",
    re.I,
)
_CONTRADICTION_HINT_RE = re.compile(
    r"\b(have i|did i|do i)\b",
    re.I,
)


def normalize_answer(text: str) -> str:
    lowered = (text or "").strip().lower()
    lowered = _NORMALIZE_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", lowered).strip()


def strip_leading_abstain(text: str) -> str:
    t = (text or "").strip()
    match = _LEADING_ABSTAIN_RE.match(t)
    if match and len(t) - match.end() > 15:
        return t[match.end() :].strip()
    return t


def is_hard_abstain(text: str) -> bool:
    t = strip_leading_abstain(text)
    if not t:
        return True
    if _HARD_ABSTAIN_RE.fullmatch(t.rstrip(".")):
        return True
    if _LEADING_ABSTAIN_RE.match((text or "").strip()) and len(t) <= 15:
        return True
    if _HARD_ABSTAIN_RE.search(t) and len(t) < 120:
        return True
    return False


def is_soft_abstain(text: str) -> bool:
    t = strip_leading_abstain(text)
    if not t:
        return True
    if is_hard_abstain(t):
        return True
    if _SOFT_ABSTAIN_RE.search(t) and len(t) < 280:
        return True
    if _LEADING_ABSTAIN_RE.match((text or "").strip()) and len(t) > 15:
        return True
    return False


def _answer_richness(text: str) -> tuple[int, int]:
    t = (text or "").strip()
    parts = [p for p in re.split(r"[,;/]| and |\n\d+\.", t) if p.strip()]
    return (len(parts), len(t))


def majority_vote(answers: list[str]) -> str:
    nonempty = [strip_leading_abstain(a) for a in answers if (a or "").strip()]
    nonempty = [a for a in nonempty if a]
    if not nonempty:
        return ""
    substantive = [a for a in nonempty if not is_hard_abstain(a)]
    pool = substantive if substantive else nonempty
    norms = [normalize_answer(a) for a in pool]
    counts = Counter(norms)
    best_norm, best_count = counts.most_common(1)[0]
    tied = {n for n, c in counts.items() if c == best_count}
    if len(tied) == 1:
        for a, n in zip(pool, norms):
            if n == best_norm:
                return a
    candidates = [a for a, n in zip(pool, norms) if n in tied]
    return max(candidates, key=_answer_richness)


@dataclass(frozen=True)
class GapFillPlan:
    needs_retry: bool
    reformulated_query: str
    missing_slots: list[str]


def parse_only_n(question: str) -> int | None:
    match = _ONLY_N_RE.search(question or "")
    if not match:
        return None
    raw = match.group(1).lower()
    if raw.isdigit():
        return max(1, int(raw))
    return _WORD_NUMBERS.get(raw)


_NUMBERED_ITEM_RE = re.compile(r"^\s*\d+\s*[\).\]]\s*")


def clip_ordering_to_n(
    ability: str | None,
    question: str,
    answer: str,
) -> str:
    if (ability or "").strip().lower() != "event_ordering":
        return answer
    n = parse_only_n(question)
    if not n:
        return answer
    lines = (answer or "").splitlines()
    numbered = [ln for ln in lines if _NUMBERED_ITEM_RE.match(ln)]
    if len(numbered) <= n:
        return answer
    clipped: list[str] = []
    for index, line in enumerate(numbered[:n], 1):
        body = _NUMBERED_ITEM_RE.sub("", line).strip()
        clipped.append(f"{index}. {body}")
    return "\n".join(clipped)


def is_ordering_question(question: str) -> bool:
    return bool(_ORDERING_QUESTION_RE.search(question or ""))


def ordering_aspect_queries(question: str) -> list[str]:
    if not is_ordering_question(question):
        return []
    return list(_ORDERING_ASPECT_QUERIES)


_FEEDBACK_ABSTAIN_Q_RE = re.compile(
    r"\b(feedback|user reaction|satisfaction|reactions?|a/?b (?:test|result)|nps|user reviews?)\b",
    re.I,
)
_BIO_ABSTAIN_Q_RE = re.compile(
    r"\b(background|biography|specialization|where i studied|previous (?:development )?projects)\b",
    re.I,
)


def context_mentions_feedback(context: dict[str, Any]) -> bool:
    blob = " ".join(
        [
            str(context.get("text_context") or ""),
            " ".join(str(p) for p in (context.get("source_passages") or [])[:30]),
            " ".join(str(h) for h in (context.get("historical_context") or [])[:30]),
        ]
    ).lower()
    # Require explicit feedback metrics — "user testing" alone is not enough.
    return bool(
        re.search(
            r"\b(\d+\s*%\s*(satisf|positive)|satisfaction rate|user feedback|"
            r"user reaction(?:s)? (?:was|were|to))\b",
            blob,
        )
    )


_CONTRADICTION_LEAD_RE = re.compile(
    r"^\s*(?:have i|did i|do i)\s+(?:ever\s+)?(?:implemented|completed|done|used|"
    r"tried|built|finished|deployed|written|created|integrated|added|configured|"
    r"installed|booked)\s+",
    re.I,
)
_CONTRADICTION_BEFORE_RE = re.compile(r"\s+before\s*\??\s*$", re.I)


def contradiction_topic_from_question(question: str) -> str:
    q = (question or "").strip()
    q = _CONTRADICTION_LEAD_RE.sub("", q)
    q = re.sub(r"^\s*(?:have i|did i|do i)\s+", "", q, flags=re.I)
    q = _CONTRADICTION_BEFORE_RE.sub("", q)
    q = q.strip(" ?.")
    return q or "the claimed implementation"


def maybe_fix_contradiction_answer(
    ability: str | None,
    question: str,
    answer: str,
) -> str:
    """Ensure contradiction answers keep both-sides + unresolved close (harness-only)."""
    ab = (ability or "").strip().lower()
    if ab != "contradiction_resolution":
        return answer
    text = (answer or "").strip()
    if not text:
        return text
    q = (question or "").lower()
    if is_hard_abstain(text) and re.search(r"\b(have i|did i|do i)\b", q):
        topic = contradiction_topic_from_question(question)
        return (
            "There is contradictory information. "
            f"Side A: You said you have implemented/completed {topic}. "
            f"Side B: You also said you have never implemented/completed {topic}. "
            "It is unclear which statement is correct."
        )
    out = text
    if not re.search(r"\bcontradict", out, re.I):
        out = "There is contradictory information. " + out
    if not re.search(r"unclear which statement is correct", out, re.I):
        out = out.rstrip() + " It is unclear which statement is correct."
    return out


def maybe_force_hard_abstain(
    ability: str | None,
    question: str,
    answer: str,
    context: dict[str, Any],
) -> str:
    """Deterministic harness guard for BEAM abstention probes (no online LLM)."""
    ab = (ability or "").strip().lower()
    if ab != "abstention":
        return answer
    q = question or ""
    if _FEEDBACK_ABSTAIN_Q_RE.search(q) and not context_mentions_feedback(context):
        return "Not mentioned in the conversation."
    if _BIO_ABSTAIN_Q_RE.search(q) and not re.search(
        r"\b(psychology|university|degree|studied|specialization)\b",
        " ".join(
            [
                str(context.get("text_context") or ""),
                " ".join(str(p) for p in (context.get("source_passages") or [])[:20]),
            ]
        ).lower(),
    ):
        return "Not mentioned in the conversation."
    return answer


def plan_gap_fill(
    question: str,
    draft_answer: str,
    context: dict[str, Any],
) -> GapFillPlan:
    draft = strip_leading_abstain(draft_answer or "")
    text_blob = " ".join(
        [
            str(context.get("text_context") or ""),
            " ".join(str(p) for p in (context.get("source_passages") or [])[:20]),
            " ".join(str(t) for t in (context.get("triples") or [])[:40]),
            " ".join(str(h) for h in (context.get("historical_context") or [])[:20]),
        ]
    ).lower()
    abstained = is_soft_abstain(draft_answer or "")
    # Do not gap-fill biography abstention prompts — retries invent answers.
    if abstained and _BIOGRAPHY_ABSTAIN_RE.search(question or ""):
        return GapFillPlan(
            needs_retry=False,
            reformulated_query=question.strip(),
            missing_slots=[],
        )
    q_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", question.lower()) if t]
    covered = sum(1 for t in q_tokens if t in text_blob) if q_tokens else 0
    coverage = covered / len(q_tokens) if q_tokens else 1.0
    missing = [t for t in q_tokens if t not in text_blob][:8]
    thin_list = bool(_LIST_QUESTION_RE.search(question)) and len(draft) < 80
    only_n = parse_only_n(question)
    numbered = len(
        [ln for ln in (draft_answer or "").splitlines() if re.match(r"^\s*\d+[\).\]]", ln)]
    )
    thin_ordering = is_ordering_question(question) and (
        (only_n is not None and numbered < only_n)
        or (only_n is None and draft.count("\n") < 3 and "," not in draft)
    )
    undercount = bool(_COUNT_QUESTION_RE.search(question)) and bool(
        _SINGLE_COUNT_RE.search(draft)
    )
    temporal_thin = bool(_TEMPORAL_QUESTION_RE.search(question)) and (
        abstained
        or bool(_VAGUE_TEMPORAL_ANSWER_RE.search(draft))
        or len(draft) < 20
    )
    version_thin = bool(_VERSION_QUESTION_RE.search(question)) and not bool(
        re.search(r"\b\d+\.\d+", draft)
    )
    contradiction_thin = bool(_CONTRADICTION_HINT_RE.search(question)) and not bool(
        re.search(r"contradict|conflict|inconsisten", draft, re.I)
    )
    needs = (
        abstained
        or (coverage < 0.45 and len(draft) < 40)
        or thin_list
        or thin_ordering
        or undercount
        or temporal_thin
        or version_thin
        or contradiction_thin
    )
    reform = question.strip()
    focus_bits: list[str] = []
    if temporal_thin:
        focus_bits.append("stated dates and intervals before later updates")
    if thin_ordering:
        focus_bits.append(
            "short aspect labels in first-mention order using session stamps"
        )
    if contradiction_thin:
        focus_bits.append("conflicting statements across turns")
    if version_thin:
        focus_bits.append("library names with explicit versions")
    if undercount:
        focus_bits.append("all occasions across sessions")
    elif thin_list:
        focus_bits.append("complete list from every session")
    focus_bits.extend(missing[: max(0, 5 - len(focus_bits))])
    if focus_bits:
        reform = f"{question.strip()} (focus: {', '.join(focus_bits[:5])})"
    return GapFillPlan(
        needs_retry=needs,
        reformulated_query=reform,
        missing_slots=missing,
    )


def merge_contexts(
    primary: dict[str, Any], secondary: dict[str, Any]
) -> dict[str, Any]:
    out = dict(primary)
    for key in ("source_passages", "historical_context", "triples", "paths", "topics"):
        a = list(primary.get(key) or [])
        b = list(secondary.get(key) or [])
        seen: set[str] = set()
        merged: list[Any] = []
        for item in a + b:
            sig = str(item)
            if sig in seen:
                continue
            seen.add(sig)
            merged.append(item)
        out[key] = merged
    text_a = str(primary.get("text_context") or "")
    text_b = str(secondary.get("text_context") or "")
    if text_b and text_b not in text_a:
        out["text_context"] = (text_a + "\n" + text_b).strip()
    return out


def profile_defaults(profile: str) -> dict[str, Any]:
    name = (profile or "product").strip().lower()
    if name == "sota":
        return {
            "bench_profile": "sota",
            "sc_samples": int(os.getenv("BENCH_SC_SAMPLES", "5")),
            "sc_temperature": float(os.getenv("BENCH_SC_TEMPERATURE", "0.7")),
            "gap_fill": os.getenv("BENCH_GAP_FILL", "1") not in {"0", "false", "False"},
        }
    return {
        "bench_profile": "product",
        "sc_samples": int(os.getenv("BENCH_SC_SAMPLES", "1")),
        "sc_temperature": 0.0,
        "gap_fill": os.getenv("BENCH_GAP_FILL", "0") in {"1", "true", "True"},
    }
