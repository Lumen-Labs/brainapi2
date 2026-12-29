import os
from pathlib import Path
from typing import Optional

import typer

plugins_app = typer.Typer(name="plugins", help="BrainAPI plugin management")
app = typer.Typer(name="brainapi", help="BrainAPI CLI", no_args_is_help=True)
app.add_typer(plugins_app, name="plugins")
from src.core.read_replica.cli import replica_app

app.add_typer(replica_app, name="replica")

from src.core.plugins.paths import install_plugins_dir

PLUGINS_DIR = install_plugins_dir()
REGISTRY_URL = os.getenv("PLUGIN_REGISTRY_URL", "https://registry.brain-api.dev")
PUBLISHER_ID = os.getenv("PLUGIN_PUBLISHER_ID", "")
PUBLISHER_API_KEY = os.getenv("PLUGIN_PUBLISHER_API_KEY", "")


def _get_manager():
    from src.core.plugins.manager import PluginManager

    return PluginManager(
        plugins_dir=PLUGINS_DIR,
        registry_url=REGISTRY_URL or None,
        publisher_id=PUBLISHER_ID or None,
        publisher_api_key=PUBLISHER_API_KEY or None,
    )


def _validate_sha256(value: Optional[str]) -> Optional[str]:
    from src.core.plugins.specs import SHA256_RE

    if value is not None and not SHA256_RE.match(value):
        raise typer.BadParameter("must be 64 lowercase hexadecimal characters")
    return value


@plugins_app.command()
def install(
    name: str = typer.Argument(..., help="Plugin name to install"),
    version: str = typer.Option("latest", "--version", "-v", help="Plugin version"),
    sha256: Optional[str] = typer.Option(
        None,
        "--sha256",
        help="Expected SHA-256 of the plugin archive (64 lowercase hex characters)",
        callback=_validate_sha256,
    ),
):
    from src.core.plugins.sync import classify_install_error

    manager = _get_manager()
    try:
        manifest = manager.install(name, version=version, sha256=sha256)
        typer.echo(f"Installed {manifest.name} v{manifest.version}")
    except Exception as exc:
        _status, code = classify_install_error(exc)
        typer.echo(f"Failed to install '{name}': {exc}", err=True)
        raise typer.Exit(code=code)


@plugins_app.command()
def sync(
    plugins: Optional[str] = typer.Option(
        None,
        "--plugins",
        help="Comma-separated name[:version][@sha256] list (defaults to BRAINAPI_PLUGINS)",
    ),
):
    from src.core.plugins.report import INSTALL_REPORT_NAME, write_status_file
    from src.core.plugins.sync import sync_plugins

    raw = plugins if plugins is not None else os.getenv("BRAINAPI_PLUGINS", "")
    manager = _get_manager()
    report = sync_plugins(manager, raw, echo=typer.echo)
    PLUGINS_DIR.mkdir(parents=True, exist_ok=True)
    write_status_file(PLUGINS_DIR, INSTALL_REPORT_NAME, report)
    if report["exitCode"] != 0:
        failed = [entry["name"] or "invalid spec" for entry in report["plugins"] if entry["exitCode"] != 0]
        typer.echo(f"Failed to install plugins: {', '.join(failed)}", err=True)
    raise typer.Exit(code=report["exitCode"])


@plugins_app.command()
def uninstall(
    name: str = typer.Argument(..., help="Plugin name to uninstall"),
):
    manager = _get_manager()
    if manager.uninstall(name):
        typer.echo(f"Uninstalled '{name}'")
    else:
        typer.echo(f"Plugin '{name}' not found", err=True)
        raise typer.Exit(code=1)


@plugins_app.command(name="list")
def list_plugins(
    remote: bool = typer.Option(False, "--remote", "-r", help="List available plugins from registry"),
):
    manager = _get_manager()
    if remote:
        try:
            plugins = manager.list_available()
        except Exception as exc:
            typer.echo(f"Failed to fetch remote plugins: {exc}", err=True)
            raise typer.Exit(code=1)
        if not plugins:
            typer.echo("No plugins available in the registry")
            return
        typer.echo("Available plugins:")
        for p in plugins:
            typer.echo(f"  {p.name} v{p.version} - {p.description}")
    else:
        plugins = manager.list_installed()
        if not plugins:
            typer.echo("No plugins installed")
            return
        typer.echo("Installed plugins:")
        for p in plugins:
            typer.echo(f"  {p.name} v{p.version} - {p.description}")


@plugins_app.command()
def info(
    name: str = typer.Argument(..., help="Plugin name to get info for"),
):
    manager = _get_manager()
    try:
        meta = manager.get_info(name)
        typer.echo(f"Name: {meta.name}")
        typer.echo(f"Version: {meta.version}")
        typer.echo(f"Author: {meta.author}")
        typer.echo(f"Description: {meta.description}")
        if meta.versions:
            typer.echo(f"Available versions: {', '.join(meta.versions)}")
    except Exception as exc:
        typer.echo(f"Failed to get info for '{name}': {exc}", err=True)
        raise typer.Exit(code=1)


@plugins_app.command()
def update(
    name: str = typer.Argument(..., help="Plugin name to update"),
):
    from src.core.plugins.sync import classify_install_error

    manager = _get_manager()
    try:
        manifest = manager.update(name)
        typer.echo(f"Updated {manifest.name} to v{manifest.version}")
    except Exception as exc:
        _status, code = classify_install_error(exc)
        typer.echo(f"Failed to update '{name}': {exc}", err=True)
        raise typer.Exit(code=code)


@plugins_app.command()
def publish(
    archive: Path = typer.Argument(..., help="Path to plugin archive (.tar.gz)"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Plugin name override"),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing version"),
):
    manager = _get_manager()
    try:
        result = manager.publish(archive, name=name, force=force)
        typer.echo(f"Published: {result}")
    except Exception as exc:
        typer.echo(f"Failed to publish: {exc}", err=True)
        raise typer.Exit(code=1)


@plugins_app.command()
def depublish(
    name: str = typer.Argument(..., help="Plugin name to remove from registry"),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Specific version to remove (omit to remove all)"),
):
    manager = _get_manager()
    try:
        result = manager.delete_remote(name, version=version)
        label = f"{name} v{version}" if version else name
        typer.echo(f"Removed '{label}' from registry: {result}")
    except Exception as exc:
        typer.echo(f"Failed to depublish '{name}': {exc}", err=True)
        raise typer.Exit(code=1)


@plugins_app.command()
def register(
    publisher_id: Optional[str] = typer.Option(None, "--id", help="Desired publisher ID (auto-generated if omitted)"),
):
    manager = _get_manager()
    try:
        result = manager.register_publisher(publisher_id=publisher_id)
        typer.echo("")
        typer.echo(f"  Publisher registered successfully!")
        typer.echo(f"  Publisher ID:  {result['publisher_id']}")
        typer.echo(f"  API Key:       {result['api_key']}")
        typer.echo("")
        typer.echo("  Save these to your environment:")
        typer.echo(f"    export PLUGIN_PUBLISHER_ID={result['publisher_id']}")
        typer.echo(f"    export PLUGIN_PUBLISHER_API_KEY={result['api_key']}")
        typer.echo("")
    except Exception as exc:
        typer.echo(f"Failed to register: {exc}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
