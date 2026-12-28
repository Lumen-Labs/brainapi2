"""CLI commands for brain snapshot export, import, and replication checks."""

from __future__ import annotations

import json
from pathlib import Path

import typer

replica_app = typer.Typer(
    name="replica",
    help="Export, import, and inspect published brain read snapshots.",
    no_args_is_help=True,
)


def _print(payload: dict) -> None:
    typer.echo(json.dumps(payload, indent=2, sort_keys=True))


@replica_app.command("export")
def export_snapshot(
    brain_id: str = typer.Option(..., "--brain-id"),
    out: Path = typer.Option(..., "--out"),
) -> None:
    from src.core.read_replica.snapshot import export_brain_snapshot

    _print(export_brain_snapshot(brain_id, out))


@replica_app.command("import")
def import_snapshot(
    source: Path = typer.Option(..., "--in"),
    brain_id: str = typer.Option("", "--brain-id"),
    drop_existing: bool = typer.Option(False, "--drop-existing"),
) -> None:
    from src.core.read_replica.snapshot import import_brain_snapshot

    _print(
        import_brain_snapshot(
            source,
            brain_id=brain_id or None,
            drop_existing=drop_existing,
        )
    )


@replica_app.command("check-replication")
def check_replication(brain_id: str = typer.Option(..., "--brain-id")) -> None:
    from src.core.read_replica.snapshot import inspect_replica_identity

    _print(inspect_replica_identity(brain_id))


@replica_app.command("prepare-replication")
def prepare_replication(brain_id: str = typer.Option(..., "--brain-id")) -> None:
    from src.core.read_replica.snapshot import create_publication

    _print(create_publication(brain_id))


@replica_app.command("revision")
def show_revision(brain_id: str = typer.Option(..., "--brain-id")) -> None:
    from src.core.read_replica.revision import format_etag, get_published_revision

    revision = get_published_revision(brain_id)
    _print(
        {
            "brain_id": brain_id,
            "revision": revision,
            "etag": format_etag(revision),
        }
    )
