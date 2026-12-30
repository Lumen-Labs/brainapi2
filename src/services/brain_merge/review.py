"""Edit the exact current connections recorded by a completed merge."""

from __future__ import annotations

from src.core.intent.lock import WriteLockBusy, brain_save_lock
from src.core.intent.retire import apply_open_update
from src.core.saving.validity import close_validity, format_instant, parse_instant
from src.services.brain_merge.operations import Receipt, busy, missing
from src.services.brain_merge.preview import digest, invalid_choice, stale

_CLOSURE_KEYS = (
    "invalid_at",
    "valid_to",
    "deprecated",
    "superseded_by",
    "superseded_at",
    "retired_reason",
)


def _records(graph, brain_id, keys):
    bulk = getattr(graph, "get_fact_records", None)
    found = bulk(list(keys), brain_id) if callable(bulk) else None
    if found is None:
        found = {key: graph.get_fact_record(key, brain_id) for key in keys}
    if any((found.get(key) or {}).get("kind") != "relationship" for key in keys):
        raise stale()
    return {key: found[key] for key in keys}


def _revision(rows, sequence):
    # Don't rely on backend label ordering, which varies between reads.
    return digest(
        sequence,
        {
            key: {k: v for k, v in row.items() if not k.endswith("labels")}
            for key, row in rows.items()
        },
    )


def _ids(flag):
    return [key for candidate in flag["candidates"] for key in candidate["relationship_ids"]]


def initialize_reviews(graph, brain_id, flags):
    if not flags:
        return {}
    rows = _records(graph, brain_id, {key for flag in flags for key in _ids(flag)})
    reviews = {}
    for flag in flags:
        group = {key: rows[key] for key in _ids(flag)}
        revision = _revision(group, 0)
        flag["review_revision"] = revision
        reviews[flag["id"]] = {
            "sequence": 0,
            "revision": revision,
            "initial": {
                key: {k: v for k, v in row["properties"].items() if k in _CLOSURE_KEYS}
                for key, row in group.items()
            },
        }
    return reviews


def _patch(graph, brain_id, key, props, *, closing=False):
    if closing:
        if not apply_open_update(graph, key, brain_id, props):
            raise stale()
    elif (
        graph.update_properties(
            key,
            "relationship",
            brain_id=brain_id,
            new_properties=props,
            properties_to_remove=[k for k in _CLOSURE_KEYS if k not in props],
        )
        is None
    ):
        raise stale()


def _closure(props):
    return {key: props[key] for key in _CLOSURE_KEYS if key in props}


def _changes(state, flag, choice, rows):
    selected = next((c for c in flag["candidates"] if c["id"] == choice), None)
    prior = state.get("choice")
    had_winner = prior not in (None, "both", "restore")
    if choice == "restore" and had_winner:
        return state["initial"]
    if choice == "both" and not had_winner:
        return {}
    if not selected:
        raise invalid_choice()
    if prior == choice:
        return {}
    stamp = format_instant()
    changes = {}
    for key, row in rows.items():
        props = row["properties"]
        if key in selected["relationship_ids"]:
            # An explicit switch after reopening can restore only connections
            # that this very review previously closed.
            if had_winner:
                changes[key] = state["initial"][key]
            continue
        if props.get("valid_to") or props.get("invalid_at"):
            continue
        start = parse_instant(props.get("valid_from") or props.get("valid_at"))
        if start and start > parse_instant(stamp):
            raise invalid_choice()
        changes[key] = _closure(
            close_validity(
                props,
                closed_at=stamp,
                superseded_by=selected["relationship_id"],
                reason="merge review",
            )
        )
    return changes


def _rollback(service, receipt, entry, state, rows):
    """Recover a partial multi-edge decision, including after worker death."""
    pending = state["pending"]
    rewound = {}
    for key, row in rows.items():
        props = row["properties"]
        before = pending["before"][key]
        actual = _closure(props)
        if actual != before and actual != pending["changes"].get(key):
            raise stale()
        # Verify the original full fingerprint before undoing any write.
        clean = {k: v for k, v in props.items() if k not in _CLOSURE_KEYS}
        rewound[key] = {**row, "properties": {**clean, **before}}
    if _revision(rewound, state["sequence"]) != state["revision"]:
        raise stale()
    for key, before in pending["before"].items():
        if _closure(rows[key]["properties"]) != before:
            _patch(service.graph, entry["output"], key, before)
    state.pop("pending")
    receipt.write(entry)
    return rewound


def _apply(service, receipt, entry, group, revision, choice):
    brain_id = entry["output"]
    current = service.data.get_brain(brain_id)
    if not current or current.id != entry["generation"] or service._ingest_running(brain_id):
        raise stale()
    flag = next((f for f in entry["result"]["flags"] if f["id"] == group), None)
    if not flag:
        raise invalid_choice()
    state = entry["reviews"][group]
    keys = _ids(flag)
    rows = _records(service.graph, brain_id, keys)
    if "pending" in state:
        rows = _rollback(service, receipt, entry, state, rows)
    if _revision(rows, state["sequence"]) != state["revision"]:
        raise stale()
    if revision == state.get("previous") and choice == state.get("choice"):
        return {"review_revision": state["revision"], "choice": choice}
    if revision != state["revision"]:
        raise stale()
    changes = _changes(state, flag, choice, rows)
    if changes:
        state["pending"] = {
            "before": {key: _closure(row["properties"]) for key, row in rows.items()},
            "changes": changes,
        }
        receipt.write(entry)
    try:
        for key, props in changes.items():
            if props == _closure(rows[key]["properties"]):
                continue
            _patch(service.graph, brain_id, key, props, closing=bool(props.get("valid_to")))
        latest = _records(service.graph, brain_id, keys)
        for key, props in changes.items():
            if _closure(latest[key]["properties"]) != props:
                raise stale()
        sequence = state["sequence"] + 1
        updated = _revision(latest, sequence)
        saved = {
            "initial": state["initial"],
            "previous": revision,
            "revision": updated,
            "sequence": sequence,
            "choice": choice,
        }
        entry["reviews"][group] = saved
        if changes and service.publish_revision:
            service.publish_revision(brain_id)
        receipt.write(entry)
    except Exception:
        if changes:
            entry["reviews"][group] = state
            _rollback(service, receipt, entry, state, _records(service.graph, brain_id, keys))
        raise
    return {"review_revision": updated, "choice": choice}


def review(service, *, output_brain_id, operation_id, difference_id, review_revision, choice):
    receipt = Receipt(operation_id)
    with receipt.claim():
        entry = receipt.read()
        if not entry or entry["status"] != "completed" or entry["output"] != output_brain_id:
            raise missing()
        try:
            with service.lifecycle.lock_brains(output_brain_id), brain_save_lock(output_brain_id):
                return _apply(service, receipt, entry, difference_id, review_revision, choice)
        except WriteLockBusy:
            raise busy() from None
