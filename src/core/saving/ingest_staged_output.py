"""Immutable, brain-scoped output for a single staging attempt."""

import json
import math
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from uuid import NAMESPACE_URL, uuid5

from pymongo.read_preferences import ReadPreference

from src.core.saving.pipeline_store import collection


def _canonical_number(value):
    if isinstance(value, float):
        special = "nan" if math.isnan(value) else None
        if special is None and math.isinf(value):
            special = "inf" if value > 0 else "-inf"
        text = None if special else json.dumps(value)
    elif isinstance(value, Decimal):
        special = "nan" if value.is_nan() else None
        if special is None and value.is_infinite():
            special = "inf" if value > 0 else "-inf"
        text = None if special else format(value, "f")
    else:
        special = None
        text = str(value)
    if special:
        return ("number", special)
    try:
        number = Decimal(text)
    except InvalidOperation:
        return ("number", text)
    if number == number.to_integral_value():
        canonical = str(int(number))
    else:
        canonical = format(number.normalize(), "f")
        if "." in canonical:
            canonical = canonical.rstrip("0").rstrip(".")
        canonical = canonical or "0"
    return ("number", canonical)


def _canonical(value):
    """Value equality after the normalization Mongo and JSON stores apply."""
    if value is None:
        normalized = ("none",)
    elif isinstance(value, str):
        normalized = ("str", value)
    elif isinstance(value, bool):
        normalized = ("bool", bool(value))
    elif isinstance(value, (int, float, Decimal)):
        normalized = _canonical_number(value)
    elif isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        normalized = (
            "datetime",
            value.replace(microsecond=(value.microsecond // 1000) * 1000).isoformat(),
        )
    elif isinstance(value, (list, tuple)):
        normalized = [_canonical(item) for item in value]
    elif isinstance(value, dict):
        normalized = {str(key): _canonical(item) for key, item in value.items()}
    elif isinstance(value, (bytes, bytearray)):
        normalized = ("bytes", bytes(value).hex())
    else:
        raise TypeError(f"Staging output is not JSON-compatible: {type(value).__name__}")
    return normalized


def _as_document(stored):
    if isinstance(stored, str):
        return json.loads(stored)
    return stored


def _matches(stored, document):
    if stored is None:
        return False
    stored = _as_document(stored)
    return all(
        _canonical(stored.get(key)) == _canonical(value)
        for key, value in document.items()
    )


def _read_stored(outputs, output_ref):
    reader = outputs
    if callable(getattr(type(outputs), "with_options", None)):
        reader = outputs.with_options(read_preference=ReadPreference.PRIMARY)
    return reader.find_one({"_id": output_ref})


def save_output(brain_id, root_id, unit_id, attempt, operations):
    """Persist JSON-compatible adapter operations before committing a unit."""
    output_ref = uuid5(
        NAMESPACE_URL, f"brainapi:staged-output:{root_id}:{unit_id}:{attempt}"
    ).hex
    outputs = collection(brain_id, "ingest_staged_outputs")
    document = {
        "import_id": root_id,
        "unit_id": unit_id,
        "attempt": attempt,
        "operations": operations,
    }
    outputs.update_one({"_id": output_ref}, {"$setOnInsert": document}, upsert=True)
    if not _matches(_read_stored(outputs, output_ref), document):
        raise ValueError("Staging attempt already has different output")
    return output_ref


def load_output(brain_id, root_id, output_ref):
    outputs = collection(brain_id, "ingest_staged_outputs")
    document = outputs.find_one({"_id": output_ref, "import_id": root_id})
    if document is None:
        raise LookupError("Staged ingestion output not found")
    return document["operations"]


def replace_output_operations(brain_id, root_id, output_ref, operations):
    outputs = collection(brain_id, "ingest_staged_outputs")
    result = outputs.update_one(
        {"_id": output_ref, "import_id": root_id},
        {"$set": {"operations": operations}},
    )
    if result.matched_count != 1:
        raise LookupError("Staged ingestion output not found")
    return operations


def commit_output(brain_id, root_id, unit_id, attempt, operations, *, revision_status=None):
    """Make immutable output eligible for publication under the current claim."""
    from src.core.saving.ingest_staging import complete_unit

    ref = save_output(brain_id, root_id, unit_id, attempt, operations)
    return complete_unit(
        brain_id, root_id, unit_id, attempt, ref,
        **({"revision_status": revision_status} if revision_status else {}),
    )


def discard_outputs(brain_id, root_id):
    """Remove private staging data owned by this brain and run."""
    from src.core.saving.ingest_staged_input import discard_inputs

    discard_inputs(brain_id, root_id)
    collection(brain_id, "ingest_staged_outputs").delete_many({"import_id": root_id})
