#!/usr/bin/env python3
"""Fill missing name_key / pred_key on an existing brain.

Idempotent and resumable: already-keyed rows are not overwritten, and the
per-brain completion marker survives process restarts. Run this before
enabling ingest conflict detection on brains with more than about 50,000
relationships.

    poetry run python scripts/backfill_conflict_keys.py --brain-id BRAIN
    poetry run python scripts/backfill_conflict_keys.py --brain-id BRAIN --max-batches 1

Uses DATA_DB / GRAPH_DB and the same connection env as the API. On Neo4j
Community Edition pass --brain-id neo4j. See docs/self-host.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _adapters():
    from src.adapters.data import DataAdapter
    from src.adapters.graph import GraphAdapter
    from src.config import config

    data = DataAdapter()
    if config.data_db == "postgresql":
        from src.lib.postgresql.data import get_postgresql_data_client

        data.add_client(get_postgresql_data_client())
    elif config.data_db == "mongo":
        from src.lib.mongo.client import _mongo_client

        data.add_client(_mongo_client)
    else:
        raise SystemExit(f"Unsupported DATA_DB={config.data_db!r}")

    graph = GraphAdapter()
    if config.graph_db == "neo4j":
        from src.lib.neo4j.client import Neo4jClient

        graph.add_client(Neo4jClient())
    elif config.graph_db == "networkx":
        from src.lib.postgresql.networkx_client import get_networkx_graph_client

        graph.add_client(get_networkx_graph_client())
    else:
        raise SystemExit(f"Unsupported GRAPH_DB={config.graph_db!r}")
    return data, graph


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--brain-id", required=True, help="Brain to backfill")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Nodes and relationships per batch (default 500)",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Stop after this many batches; omit to run until done",
    )
    parser.add_argument(
        "--enqueue",
        action="store_true",
        help="Queue a Celery worker instead of running inline",
    )
    args = parser.parse_args(argv)

    if args.enqueue:
        from src.core.saving.conflict_key_backfill import enqueue_conflict_key_backfill

        task_id = enqueue_conflict_key_backfill(args.brain_id)
        print(json.dumps({"brain_id": args.brain_id, "task_id": task_id}, indent=2))
        return 0

    from src.core.saving.conflict_key_backfill import (
        DEFAULT_BACKFILL_BATCH,
        run_conflict_key_backfill,
    )

    data, graph = _adapters()
    kwargs: dict = {}
    if args.max_batches is not None:
        kwargs["max_batches"] = args.max_batches
    kwargs["batch_size"] = (
        args.batch_size
        if args.batch_size is not None
        else DEFAULT_BACKFILL_BATCH
    )
    summary = run_conflict_key_backfill(
        graph, data, args.brain_id, **kwargs
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary.get("status") == "done" else 2


if __name__ == "__main__":
    raise SystemExit(main())
