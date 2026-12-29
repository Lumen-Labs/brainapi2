import os
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from src.core.plugins.report import collect_status_reports
from src.services.plugin_enablement import installed_catalog, summarize_manifest

plugin_status_router = APIRouter(prefix="/system", tags=["system"])

_DEFAULT_PLUGINS_DIR = Path(__file__).resolve().parents[4] / "plugins"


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
