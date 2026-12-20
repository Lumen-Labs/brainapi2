"""Public progress for independent text documents sharing one publication."""



BATCH_ACTIVE = {"batch_staging", "batch_publishing", "batch_publish_partial"}


def ingest_phase(run):
    state = run["status"]
    return state.removeprefix("batch_") if state in BATCH_ACTIVE else state


def active_status(run, phase):
    candidate = f"batch_{phase}"
    if run.get("resolve_mode") == "batch" and candidate in BATCH_ACTIVE:
        return candidate
    return phase


def public_items(run):
    from src.core.saving.effective_dates import REVISION_HINT

    status = ingest_phase(run)

    def item_state(unit):
        state = unit["state"]
        if unit.get("revision_status"):
            return unit["revision_status"]
        if state == "failed":
            return "failed"
        if status in {"completed", "partial_failed"}:
            return "published" if state == "complete" else "not_published"
        if status == "cancelled":
            return (
                "published"
                if state == "complete" and run.get("mode") == "keep_saved"
                else "not_published"
            )
        if status == "failed":
            return "not_published"
        if status in {"publish_partial", "rollback_failed"}:
            return "publication_unconfirmed"
        return "staged" if state == "complete" else state

    return [
        {
            "index": unit["ordinal"],
            "status": item_state(unit),
            **({"error": unit["error"]} if unit.get("error") else {}),
            **({"error_code": unit["error_code"], "retryable": True}
               if unit.get("retryable") else {}),
            **({"revision_hint": REVISION_HINT}
               if unit.get("revision_status") == "skipped_ambiguous" else {}),
        }
        for unit in sorted(run["units"].values(), key=lambda u: u["ordinal"])
    ]
