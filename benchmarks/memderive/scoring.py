from __future__ import annotations

import json
import math
import re
from typing import Any

from evals.metrics import exact_match, tokenize

EVENT_ID_RE = re.compile(
    r"\b(?:event\s*)?(?:id\s*[:=]\s*)?\[?([eE]\d+)\]?\b"
)
UNKNOWN_LABELS = {"unknown", "unk", "not found", "not found in retrieved context"}
ZERO_LABELS = {"justified-zero", "justified_zero", "empty", "zero"}
ANSWERABLE_LABELS = {"answerable", "known"}


def normalize_label(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    if text in UNKNOWN_LABELS or text in {"⊥", "bot", "none"}:
        return "unknown"
    if text in ZERO_LABELS:
        return "justified-zero"
    if text in ANSWERABLE_LABELS:
        return "answerable"
    return text


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        tokens = tokenize(text)
        for tok in tokens:
            try:
                return float(tok)
            except ValueError:
                continue
    return None


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in {"true", "yes", "1"}:
        return True
    if text in {"false", "no", "0"}:
        return False
    return None


def _as_set(value: Any) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip().lower() for item in value if str(item).strip()}
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return {str(item).strip().lower() for item in parsed}
        except json.JSONDecodeError:
            pass
    parts = re.split(r"[,;/]| and ", text)
    items = {part.strip().lower() for part in parts if part.strip()}
    return items or None


def answers_equal(prediction: Any, gold: Any, gold_type: str, aliases: list[str] | None = None) -> bool:
    kind = (gold_type or "entity").strip().lower()
    if kind in {"unknown"}:
        return normalize_label(prediction) == "unknown" or str(prediction or "").strip() == ""
    if kind in {"number", "count", "total"}:
        pred_n = _as_number(prediction)
        gold_n = _as_number(gold)
        if pred_n is None or gold_n is None:
            return False
        return math.isclose(pred_n, gold_n, rel_tol=0.0, abs_tol=1e-9)
    if kind in {"boolean", "bool"}:
        pred_b = _as_bool(prediction)
        gold_b = _as_bool(gold)
        return pred_b is not None and pred_b == gold_b
    if kind in {"set", "collection"}:
        pred_s = _as_set(prediction)
        gold_s = _as_set(gold)
        return bool(pred_s) and pred_s == gold_s
    pred_text = str(prediction or "")
    candidates = [str(gold or "")]
    candidates.extend(str(item) for item in (aliases or []))
    return exact_match(pred_text, candidates[0], candidates[1:])


def extract_citations(text: str, known_ids: set[str] | None = None) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in EVENT_ID_RE.finditer(text or ""):
        event_id = match.group(1).lower()
        if known_ids is not None and event_id not in known_ids:
            continue
        if event_id in seen:
            continue
        seen.add(event_id)
        found.append(event_id)
    if known_ids:
        blob = f" {str(text or '').lower()} "
        for event_id in sorted(known_ids):
            if event_id in seen:
                continue
            if re.search(rf"\b{re.escape(event_id)}\b", blob):
                seen.add(event_id)
                found.append(event_id)
    return found


def infer_label(prediction: Any, gold_type: str) -> str:
    text = str(prediction or "").strip().lower()
    if not text or text in UNKNOWN_LABELS:
        return "unknown"
    if gold_type in {"number", "count", "total"}:
        number = _as_number(prediction)
        if number == 0:
            return "justified-zero"
        if number is not None:
            return "answerable"
    return "answerable"


def citation_scores(
    cited: list[str],
    support: list[str] | None,
    witnesses: list[list[str]] | None,
) -> dict[str, float | None]:
    cited_set = {item.lower() for item in cited if item}
    support_set = {item.lower() for item in (support or []) if item}
    if not cited_set:
        precision = None if support_set else 1.0
    else:
        precision = len(cited_set & support_set) / len(cited_set)
    recall = None
    witness_lists = witnesses or ([] if not support_set else [list(support_set)])
    best = 0.0
    any_witness = False
    for witness in witness_lists:
        wset = {item.lower() for item in witness if item}
        if not wset:
            continue
        any_witness = True
        best = max(best, len(cited_set & wset) / len(wset))
    if any_witness:
        recall = best
    elif not cited_set:
        recall = 1.0
    f1 = None
    if precision is not None and recall is not None:
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
    return {
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_f1": f1,
    }


def score_answer(
    *,
    prediction: Any,
    predicted_label: str | None,
    gold_label: str,
    gold_answer: Any,
    gold_type: str,
    aliases: list[str] | None,
    cited: list[str],
    support: list[str] | None,
    witnesses: list[list[str]] | None,
) -> dict[str, Any]:
    gold_lab = normalize_label(gold_label)
    pred_lab = normalize_label(predicted_label or infer_label(prediction, gold_type))
    label_ok = pred_lab == gold_lab
    if gold_lab == "unknown":
        answer_ok = pred_lab == "unknown"
    else:
        answer_ok = answers_equal(prediction, gold_answer, gold_type, aliases)
    cites = citation_scores(cited, support, witnesses)
    p_e = cites["citation_precision"]
    r_w = cites["citation_recall"]
    witnessed = bool(
        answer_ok
        and p_e is not None
        and r_w is not None
        and p_e >= 0.5
        and r_w >= 0.5
    )
    return {
        "gold_label": gold_lab,
        "predicted_label": pred_lab,
        "ansbl_acc": label_ok,
        "ans_acc": answer_ok,
        "wit_acc": witnessed,
        **cites,
    }
