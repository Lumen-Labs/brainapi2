from __future__ import annotations

import hmac
import importlib.util
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import anyio
import anyio.to_thread
import contextvars
import logging
import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

from brainapi_plugin_sdk.broker import BrokerClient, current_token
from brainapi_plugin_sdk.compat import install_core_aliases
from brainapi_plugin_sdk.context import PluginContext

logger = logging.getLogger("brainapi_plugin_sdk.host")

MANIFEST_FILENAME = "plugin.yaml"
SECRET_HEADER = "x-host-secret"
TOKEN_HEADER = "x-capability-token"
FORWARDED_REQUEST_HEADERS = ("content-type", "accept")
FORWARDED_RESPONSE_HEADERS = ("content-type",)


@dataclass
class HostConfig:
    plugin_dir: Path
    broker_url: str = ""
    host_secret: str = ""
    call_timeout: float = 5.0
    max_candidates: int = 200
    max_body_bytes: int = 1_048_576
    allow_insecure: bool = False
    warmup: bool = False
    warmup_timeout: float = 120.0
    broker_transport: Optional[httpx.BaseTransport] = None

    @classmethod
    def from_env(cls) -> "HostConfig":
        return cls(
            plugin_dir=Path(os.environ["PLUGIN_DIR"]),
            broker_url=os.environ.get("BRAINAPI_BROKER_URL", ""),
            host_secret=os.environ.get("PLUGIN_HOST_SECRET", ""),
            call_timeout=float(os.environ.get("PLUGIN_CALL_TIMEOUT_SECONDS", "5")),
            max_candidates=int(os.environ.get("PLUGIN_MAX_CANDIDATES", "200")),
            warmup=os.environ.get("PLUGIN_WARMUP", "1").strip().lower() not in {"0", "false", "no", "off"},
            warmup_timeout=float(os.environ.get("PLUGIN_WARMUP_TIMEOUT_SECONDS", "120")),
        )


@dataclass
class LoadedPlugin:
    name: str
    version: str
    runtime: str
    permissions: list[str]
    context: PluginContext
    inner: Optional[FastAPI] = None
    module: Any = None
    errors: list[str] = field(default_factory=list)


class InvokeRequest(BaseModel):
    kind: Literal["rerank", "retrieve"]
    name: str = Field(min_length=1, max_length=64)
    token: str = Field(min_length=1, max_length=4096)
    args: dict[str, Any] = Field(default_factory=dict)


def _read_manifest(plugin_dir: Path) -> dict[str, Any]:
    with open(plugin_dir / MANIFEST_FILENAME, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("plugin.yaml must be a mapping")
    for key in ("name", "version", "entry_point"):
        if not data.get(key):
            raise ValueError(f"plugin.yaml is missing '{key}'")
    return data


def load_plugin(config: HostConfig, broker: Optional[BrokerClient]) -> LoadedPlugin:
    manifest = _read_manifest(config.plugin_dir)
    name = str(manifest["name"])
    context = PluginContext(name, broker)
    install_core_aliases()
    plugin_dir = str(config.plugin_dir.resolve())
    if plugin_dir not in sys.path:
        sys.path.insert(0, plugin_dir)
    entry = str(manifest["entry_point"])
    entry_file = entry if entry.endswith(".py") else f"{entry}.py"
    entry_path = config.plugin_dir / entry_file
    module_name = "brainapi_sandboxed_" + "".join(ch if ch.isalnum() else "_" for ch in name)
    spec = importlib.util.spec_from_file_location(module_name, entry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {entry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    register = getattr(module, "register", None)
    if not callable(register):
        raise ImportError("Plugin has no callable 'register'")
    register(context)
    permissions = [str(item) for item in (manifest.get("permissions") or [])]
    plugin = LoadedPlugin(
        name=name,
        version=str(manifest["version"]),
        runtime=str(manifest.get("runtime") or "inprocess"),
        permissions=permissions,
        context=context,
        module=module,
    )
    if context._routers:
        inner = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        for router, kwargs in context._routers:
            inner.include_router(router, **kwargs)
        plugin.inner = inner
    return plugin


def _bounded_k(raw: Any, default: int, config: HostConfig) -> int:
    if raw is None:
        return max(1, min(default, config.max_candidates))
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise HTTPException(status_code=422, detail="Invalid k.")
    return max(1, min(raw, config.max_candidates))


THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def cpu_limit(cgroup_file: str = "/sys/fs/cgroup/cpu.max") -> int:
    try:
        quota, period = Path(cgroup_file).read_text().split()[:2]
        if quota != "max":
            return max(1, -(-int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, os.cpu_count() or 1)


def limit_native_threads() -> None:
    value = str(cpu_limit())
    for name in THREAD_ENV_VARS:
        os.environ.setdefault(name, value)


def _warm_up(plugin: LoadedPlugin, done: threading.Event) -> None:
    try:
        sample = [
            {"id": "warmup-1", "text": "warmup passage one", "score": 0.5},
            {"id": "warmup-2", "text": "warmup passage two", "score": 0.4},
        ]
        for name, fn in sorted(plugin.context._search_rerankers.items()):
            try:
                fn("warmup", sample, 2)
            except Exception:
                logger.warning("Warmup call for reranker %s failed", name, exc_info=True)
    finally:
        done.set()


def create_host_app(config: HostConfig) -> FastAPI:
    limit_native_threads()
    if not config.host_secret and not config.allow_insecure:
        raise RuntimeError("PLUGIN_HOST_SECRET is required.")
    broker = (
        BrokerClient(config.broker_url, transport=config.broker_transport)
        if config.broker_url
        else None
    )
    plugin = load_plugin(config, broker)
    app = FastAPI(
        title=f"BrainAPI plugin host: {plugin.name}",
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
    )
    app.state.plugin = plugin
    warmed = threading.Event()
    started_at = time.monotonic()
    if config.warmup and plugin.context._search_rerankers:
        threading.Thread(target=_warm_up, args=(plugin, warmed), daemon=True).start()
    else:
        warmed.set()

    def is_ready() -> bool:
        return warmed.is_set() or time.monotonic() - started_at > config.warmup_timeout

    def authorize(request: Request) -> None:
        if config.allow_insecure and not config.host_secret:
            return
        supplied = request.headers.get(SECRET_HEADER, "")
        if not hmac.compare_digest(supplied.encode(), config.host_secret.encode()):
            raise HTTPException(status_code=401, detail="Invalid host credentials.")

    @app.get("/healthz")
    def healthz(response: Response) -> dict[str, str]:
        if not is_ready():
            response.status_code = 503
            return {"status": "warming", "plugin": plugin.name}
        return {"status": "ok", "plugin": plugin.name}

    @app.get("/manifest")
    def manifest(request: Request) -> dict[str, Any]:
        authorize(request)
        return {
            "plugin": plugin.name,
            "version": plugin.version,
            "runtime": plugin.runtime,
            "permissions": plugin.permissions,
            "rerankers": sorted(plugin.context._search_rerankers),
            "retrievers": sorted(plugin.context._search_retrievers),
            "has_routes": plugin.inner is not None,
        }

    @app.post("/invoke")
    async def invoke(body: InvokeRequest, request: Request) -> dict[str, Any]:
        authorize(request)
        if body.kind == "rerank":
            fn = plugin.context._search_rerankers.get(body.name.lower())
        else:
            fn = plugin.context._search_retrievers.get(body.name.lower())
        if fn is None:
            raise HTTPException(status_code=404, detail="Unknown plugin hook.")
        args = body.args
        if body.kind == "rerank":
            candidates = args.get("candidates")
            if not isinstance(candidates, list) or len(candidates) > config.max_candidates:
                raise HTTPException(status_code=422, detail="Invalid candidates.")
            call_args = (str(args.get("query") or ""), candidates, _bounded_k(args.get("k"), len(candidates), config))
        else:
            call_args = (str(args.get("query") or ""), str(args.get("brain_id") or ""), _bounded_k(args.get("k"), 10, config))

        def run() -> Any:
            current_token.set(body.token)
            return fn(*call_args)

        bound = contextvars.copy_context()

        try:
            with anyio.fail_after(config.call_timeout):
                result = await anyio.to_thread.run_sync(
                    lambda: bound.run(run), abandon_on_cancel=True
                )
        except TimeoutError:
            raise HTTPException(status_code=504, detail="Plugin call timed out.")
        except HTTPException:
            raise
        except Exception:
            logger.exception("Plugin call failed")
            raise HTTPException(status_code=502, detail="Plugin failed.")
        if body.kind == "retrieve":
            ids, scores, texts = result
            result = {"ids": list(ids), "scores": dict(scores), "texts": dict(texts)}
        return {"result": result}

    @app.api_route("/plugin/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def plugin_route(path: str, request: Request) -> Response:
        authorize(request)
        if plugin.inner is None:
            raise HTTPException(status_code=404, detail="This plugin has no routes.")
        if any(segment in ("", ".", "..") for segment in path.split("/")) or "\\" in path or "\x00" in path:
            raise HTTPException(status_code=400, detail="Invalid path.")
        body = await request.body()
        if len(body) > config.max_body_bytes:
            raise HTTPException(status_code=413, detail="Request too large.")
        method = request.method
        targets = [f"/{path}", f"/{plugin.name}/{path}"]
        token = request.headers.get(TOKEN_HEADER, "")
        forwarded = {
            key: value
            for key, value in request.headers.items()
            if key.lower() in FORWARDED_REQUEST_HEADERS
        }

        async def call() -> httpx.Response:
            current_token.set(token or None)
            transport = httpx.ASGITransport(app=plugin.inner)
            async with httpx.AsyncClient(transport=transport, base_url="http://plugin") as client:
                response = None
                for target in targets:
                    response = await client.request(
                        method,
                        target,
                        params=dict(request.query_params),
                        content=body,
                        headers=forwarded,
                    )
                    if response.status_code != 404:
                        break
                return response

        try:
            with anyio.fail_after(config.call_timeout):
                upstream = await call()
        except TimeoutError:
            raise HTTPException(status_code=504, detail="Plugin call timed out.")
        except HTTPException:
            raise
        except Exception:
            logger.exception("Plugin call failed")
            raise HTTPException(status_code=502, detail="Plugin failed.")
        headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() in FORWARDED_RESPONSE_HEADERS
        }
        return Response(content=upstream.content, status_code=upstream.status_code, headers=headers)

    return app
