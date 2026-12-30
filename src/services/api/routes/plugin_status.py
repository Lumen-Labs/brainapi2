import os
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from src.core.plugins.report import collect_status_reports
from src.services.plugin_enablement import installed_catalog, summarize_manifest

plugin_status_router = APIRouter(prefix="/system", tags=["system"])

_DEFAULT_PLUGINS_DIR = Path(__file__).resolve().parents[4] / "plugins"


class SandboxProcessReport(BaseModel):
    pid: Optional[int] = None
    generation: Optional[int] = None
    content_hash: Optional[str] = None
    error: Optional[str] = None
    plugins: dict[str, str] = Field(default_factory=dict)
    plugin_errors: dict[str, str] = Field(default_factory=dict)
    in_flight: Optional[int] = None


class SandboxPluginStatusResponse(BaseModel):
    process: Optional[SandboxProcessReport] = Field(
        default=None,
        description="Desired-state report for this API process, or null before the reconciler starts.",
    )
    processes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Latest desired-state report written by each live API process.",
    )
    registered: list[str] = Field(
        default_factory=list,
        description="Sandboxed plugin names currently registered in this process.",
    )


class PluginStatusResponse(BaseModel):
    services: dict[str, Optional[dict[str, Any]]] = Field(
        description="Latest plugin load report per service (api, mcp, worker); null when the service has not reported."
    )
    catalog: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Manifest summaries (scope, runtime, permissions) of installed plugins.",
    )
    install: Optional[dict[str, Any]] = Field(
        default=None,
        description="Latest BRAINAPI_PLUGINS install report written at container start, if any.",
    )


@plugin_status_router.get(path="/plugins/sandbox", response_model=SandboxPluginStatusResponse)
async def get_sandbox_plugin_status():
    """
    Report the sandboxed plugin state applied by this process and its peers.
    """
    from src.core.plugins.sandbox_state import sandbox_status

    return sandbox_status()


@plugin_status_router.get(path="/plugins", response_model=PluginStatusResponse)
async def get_plugin_status(request: Request):
    """
    Get the plugin load reports for the API, MCP, and worker services.
    """
    plugins_dir = getattr(request.app.state, "plugins_dir", None) or Path(
        os.getenv("PLUGINS_DIR", str(_DEFAULT_PLUGINS_DIR))
    )
    api_report = getattr(request.app.state, "plugin_report", None)
    response = collect_status_reports(Path(plugins_dir), {"api": api_report})
    summaries = [
        summarize_manifest(manifest)
        for manifest in installed_catalog(plugins_dir)
    ]
    return {**response, "catalog": summaries}
