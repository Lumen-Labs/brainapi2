"""Compatibility checks run on the original hosts, before any archive moves."""

from __future__ import annotations

from typing import Any

from src.services.brain_merge.errors import BrainMergeError


def validate_source(service, brain_id: str, brain) -> dict[str, Any]:
    from src.core.backups.embeddings import current_embedding_model

    # Workbooks live outside the graph and document stores on PostgreSQL. Check
    # even if the workbook experiment was subsequently switched off.
    client = getattr(service.data, "data", service.data)
    connect = getattr(client, "_brain_connection", None)
    if callable(connect):
        try:
            with connect(brain_id) as connection, connection.cursor() as cursor:
                cursor.execute("SELECT to_regclass('public.spreadsheets') IS NOT NULL")
                if cursor.fetchone()[0]:
                    cursor.execute("SELECT EXISTS (SELECT 1 FROM public.spreadsheets)")
                    if cursor.fetchone()[0]:
                        raise BrainMergeError(
                            "This brain has spreadsheet tables that cannot be merged.",
                            code="SPREADSHEETS_UNSUPPORTED",
                        )
        except BrainMergeError:
            raise
        except Exception as error:
            raise BrainMergeError(
                "Could not check this brain for spreadsheet tables.",
                code="BRAIN_MERGE_SOURCE_UNAVAILABLE",
                status_code=503,
            ) from error
    return {
        "ingest_node_policy": getattr(brain, "ingest_node_policy", None),
        "embedding_model": current_embedding_model(),
    }
