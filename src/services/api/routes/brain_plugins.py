import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from src.services.api.errors import error_response
from src.services.data.main import data_adapter
from src.services.plugin_enablement import (
    BrainNotFoundForPluginsError,
    InvalidPluginNameError,
    PluginEnablementService,
    PluginNotInstalledError,
    installed_catalog,
)

brain_plugins_router = APIRouter(prefix="/system", tags=["system"])

_DEFAULT_PLUGINS_DIR = Path(__file__).resolve().parents[4] / "plugins"


class BrainPluginsResponse(BaseModel):
    opt_in_required: bool = Field(
        description="Whether this deployment only serves plugins a brain has opted in to."
    )
    enabled: list[str] = Field(description="Plugin names this brain has enabled.")
    installed: list[dict[str, Any]] = Field(
        description="Manifest summaries of plugins installed on this deployment."
    )
    unavailable: list[str] = Field(
        default_factory=list,
        description="Enabled sandbox plugins whose circuit breaker is open.",
    )


class ReplaceBrainPluginsRequest(BaseModel):
    plugins: list[str] = Field(default_factory=list)


def _service(request: Request) -> PluginEnablementService:
    plugins_dir = getattr(request.app.state, "plugins_dir", None) or Path(
        os.getenv("PLUGINS_DIR", str(_DEFAULT_PLUGINS_DIR))
    )
    return PluginEnablementService(
        data=data_adapter,
        catalog=lambda: installed_catalog(plugins_dir),
    )


def _failure(request: Request, error: Exception):
    if isinstance(error, BrainNotFoundForPluginsError):
        return error_response(
            request,
            status_code=404,
            detail=f"Brain '{error}' was not found.",
            code="BRAIN_NOT_FOUND",
        )
    if isinstance(error, PluginNotInstalledError):
        return error_response(
            request,
            status_code=404,
            detail=f"Plugin '{error}' is not installed on this deployment.",
            code="PLUGIN_NOT_INSTALLED",
            resolution="Install the plugin on the deployment before enabling it for a brain.",
        )
    return error_response(
        request,
        status_code=400,
        detail=f"Invalid plugin name '{error}'.",
        code="INVALID_PLUGIN_NAME",
    )


_HANDLED = (
    BrainNotFoundForPluginsError,
    PluginNotInstalledError,
    InvalidPluginNameError,
)


@brain_plugins_router.get(
    path="/brains/{brain_id}/plugins", response_model=BrainPluginsResponse
)
async def get_brain_plugins(brain_id: str, request: Request):
    """
    Get the plugins a brain has enabled and the plugins installed on this deployment.
    """
    try:
        return _service(request).state(brain_id)
    except _HANDLED as error:
        return _failure(request, error)


@brain_plugins_router.put(
    path="/brains/{brain_id}/plugins", response_model=BrainPluginsResponse
)
async def replace_brain_plugins(
    brain_id: str, body: ReplaceBrainPluginsRequest, request: Request
):
    """
    Replace the full set of plugins a brain has enabled. Idempotent.
    """
    try:
        return _service(request).replace(brain_id, body.plugins)
    except _HANDLED as error:
        return _failure(request, error)


@brain_plugins_router.put(
    path="/brains/{brain_id}/plugins/{plugin}", response_model=BrainPluginsResponse
)
async def enable_brain_plugin(brain_id: str, plugin: str, request: Request):
    """
    Enable one installed plugin for a brain.
    """
    try:
        return _service(request).enable(brain_id, plugin)
    except _HANDLED as error:
        return _failure(request, error)


@brain_plugins_router.delete(
    path="/brains/{brain_id}/plugins/{plugin}", response_model=BrainPluginsResponse
)
async def disable_brain_plugin(brain_id: str, plugin: str, request: Request):
    """
    Disable a plugin for a brain.
    """
    try:
        return _service(request).disable(brain_id, plugin)
    except _HANDLED as error:
        return _failure(request, error)
