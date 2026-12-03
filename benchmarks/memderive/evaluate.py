from __future__ import annotations

from typing import Any

from memderive.answer import answer_question
from memderive.arms import build_arms
from memderive.config import Settings
from memderive.metrics import refresh_rates, summarize_end_state, usd_per_query
from memderive.scoring import score_answer


def _query_payload(base: dict[str, Any], overlay: dict[str, Any] | None = None) -> dict[str, Any]:
    row = dict(base)
    if overlay:
        row.update({k: v for k, v in overlay.items() if v is not None})
    return row


def _score_row(
    question: dict[str, Any],
    answer: dict[str, Any],
    arm_notes: list[str],
    degraded: list[str],
    retrieve_ms: float,
) -> dict[str, Any]:
    scored = score_answer(
        prediction=answer.get("prediction"),
        predicted_label=answer.get("predicted_label"),
        gold_label=str(question.get("gold_label") or ""),
        gold_answer=question.get("gold_answer"),
        gold_type=str(question.get("gold_type") or "entity"),
        aliases=list(question.get("aliases") or []),
        cited=list(answer.get("cited") or []),
        support=list(question.get("support") or []),
        witnesses=list(question.get("witnesses") or []),
    )
    return {
        **question,
        **answer,
        **scored,
        "notes": arm_notes,
        "degraded": degraded,
        "retrieve_ms": retrieve_ms,
        "latency_ms": float(answer.get("latency_ms") or 0.0) + float(retrieve_ms or 0.0),
        "question": question.get("question"),
        "query_id": question.get("id"),
        "as_of": question.get("as_of"),
        "gold_answer": question.get("gold_answer"),
        "raw": None,
    }


def evaluate_world(
    settings: Settings,
    world: dict[str, Any],
    *,
    dry_run: bool,
    client: Any = None,
    selected_arms: list[str] | None = None,
) -> dict[str, Any]:
    if not dry_run:
        settings.require_live_llm()
    known_ids = {str(event["id"]).lower() for event in world.get("events") or []}
    arms = build_arms(
        settings, world, dry_run=dry_run, client=client, selected=selected_arms
    )
    ingest_stats: dict[str, Any] = {}
    for name, arm in arms.items():
        ingest = getattr(arm, "ingest", None) or getattr(getattr(arm, "brain", None), "ingest", None)
        if callable(ingest):
            ingest_stats[name] = ingest()
    per_arm: dict[str, Any] = {}
    for name, arm in arms.items():
        end_rows = []
        for question in world.get("queries") or []:
            retrieved = arm.query(question)
            answered = answer_question(
                settings,
                question,
                retrieved.passages,
                dry_run=dry_run,
                known_ids=known_ids,
            )
            end_rows.append(
                _score_row(
                    question,
                    answered,
                    retrieved.notes,
                    retrieved.degraded,
                    retrieved.latency_ms,
                )
            )
        checkpoint_rows = []
        questions_by_id = {q["id"]: q for q in (world.get("queries") or [])}
        for checkpoint in world.get("checkpoints") or []:
            as_of = checkpoint.get("as_of")
            for overlay in checkpoint.get("queries") or []:
                base = questions_by_id.get(overlay.get("id") or overlay.get("query_id"))
                if not base:
                    continue
                question = _query_payload(base, overlay)
                question["id"] = overlay.get("id") or overlay.get("query_id") or base["id"]
                question["as_of"] = as_of
                retrieved = arm.query(question)
                answered = answer_question(
                    settings,
                    question,
                    retrieved.passages,
                    dry_run=dry_run,
                    known_ids=known_ids,
                )
                row = _score_row(
                    question,
                    answered,
                    retrieved.notes,
                    retrieved.degraded,
                    retrieved.latency_ms,
                )
                row["checkpoint_id"] = checkpoint.get("id")
                checkpoint_rows.append(row)
        summary = summarize_end_state(end_rows)
        summary["usd_per_query"] = usd_per_query(
            end_rows,
            input_usd_per_1m=settings.input_usd_per_1m,
            output_usd_per_1m=settings.output_usd_per_1m,
        )
        summary["maintenance"] = refresh_rates(
            list(world.get("transitions") or []), checkpoint_rows
        )
        per_arm[name] = {
            "end_state": end_rows,
            "checkpoints": checkpoint_rows,
            "summary": summary,
        }
    return {
        "world_id": world.get("world_id"),
        "suite_version": world.get("suite_version"),
        "source": world.get("source"),
        "dry_run": dry_run,
        "claims_allowed": False if dry_run else None,
        "ingest": ingest_stats,
        "arms": per_arm,
        "preregistered": settings.preregistered,
    }
