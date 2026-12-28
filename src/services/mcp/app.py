import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import dotenv
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

_project_root = Path(__file__).resolve().parent.parent.parent.parent
dotenv.load_dotenv(_project_root / ".env")

from src.lib.disable_langchain_tracing import disable_langchain_tracing

disable_langchain_tracing()

from src.lib.tracing.middleware import TraceMiddleware
from src.lib.tracing.runtime import start_runtime_monitoring, stop_runtime_monitoring
from src.services.mcp.errors import DatabaseOutageMiddleware
from src.services.mcp.scoped import ScopedTransport, scoped_app
from src.services.mcp.main import (
    auth_principal_var,
    auth_scopes_var,
    auth_token_var,
    mcp,
    oauth_provider,
)
from src.services.mcp.oauth_introspect import make_introspect_handler

PLUGINS_DIR = Path(os.getenv("PLUGINS_DIR", str(_project_root / "plugins")))

logger = logging.getLogger("brainapi.plugins")


def _load_mcp_plugins():
    from src.core.plugins.context import PluginContext
    from src.core.plugins.loader import PluginLoader

    ctx = PluginContext.from_mcp(mcp)
    from src.core.plugins.paths import plugin_search_dirs

    search_dirs = plugin_search_dirs(_project_root)
    loader = PluginLoader(
        plugins_dir=search_dirs[0],
        context=ctx,
        extra_dirs=search_dirs[1:],
    )
    results = loader.load_all()
    _log_plugin_banner(loader, results)
    failed = sorted(name for name, loaded in results.items() if not loaded)
    default_policy = (
        "warn" if os.getenv("ENV", "production").lower() == "development" else "fail"
    )
    policy = os.getenv("PLUGIN_FAILURE_POLICY", default_policy).strip().lower()
    if policy not in {"fail", "warn"}:
        raise RuntimeError("PLUGIN_FAILURE_POLICY must be 'fail' or 'warn'")
    if failed and policy == "fail":
        raise RuntimeError(f"Required plugins failed to load: {', '.join(failed)}")


def _log_plugin_banner(loader, results: dict[str, bool]):
    loaded = loader.loaded_plugins
    total = len(results)
    ok = sum(1 for v in results.values() if v)
    failed = total - ok

    lines = [
        "",
        "\033[35m ╔══════════════════════════════════════════════════════╗\033[0m",
        "\033[35m ║\033[0m          \033[1;35m⚡  BrainAPI MCP Plugin System  ⚡\033[0m          \033[35m║\033[0m",
        "\033[35m ╠══════════════════════════════════════════════════════╣\033[0m",
    ]

    if total == 0:
        lines.append(
            "\033[35m ║\033[0m  \033[2mNo plugins installed\033[0m                                \033[35m║\033[0m"
        )
    else:
        for name, success in results.items():
            manifest = loaded.get(name)
            if success and manifest:
                ver = f"v{manifest.version}"
                status = "\033[32m✔ loaded\033[0m"
                label = f"{manifest.name} ({ver})"
            else:
                status = "\033[31m✘ failed\033[0m"
                label = name
            padded = f"  {status}  {label}"
            visible_len = len(f"  ✔ loaded  {label}")
            pad = 54 - visible_len
            lines.append(f"\033[35m ║\033[0m{padded}{' ' * max(pad, 1)}\033[35m║\033[0m")

    lines.append("\033[35m ╠══════════════════════════════════════════════════════╣\033[0m")
    summary_parts = [f"\033[1;32m{ok} loaded\033[0m"]
    if failed:
        summary_parts.append(f"\033[1;31m{failed} failed\033[0m")
    summary_text = f"  {' · '.join(summary_parts)}"
    visible_summary_len = len(f"  {ok} loaded" + (f" · {failed} failed" if failed else ""))
    summary_pad = 54 - visible_summary_len
    lines.append(f"\033[35m ║\033[0m{summary_text}{' ' * max(summary_pad, 1)}\033[35m║\033[0m")
    lines.append("\033[35m ╚══════════════════════════════════════════════════════╝\033[0m")
    lines.append("")

    print("\n".join(lines))


_load_mcp_plugins()

_mcp_app = mcp.streamable_http_app()


@asynccontextmanager
async def _lifespan(app):
    start_runtime_monitoring("brainapi-mcp")
    async with _mcp_app.router.lifespan_context(app), scoped_app.router.lifespan_context(app):
        try:
            yield
        finally:
            stop_runtime_monitoring("brainapi-mcp")


class AuthContextMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            raw_headers = list(scope.get("headers", []))
            headers = dict(raw_headers)
            token = None
            brainpat = headers.get(b"brainpat")
            if brainpat and b"authorization" not in headers:
                raw_headers.append((b"authorization", b"Bearer " + brainpat))
                scope = {**scope, "headers": raw_headers}
            if brainpat:
                token = brainpat.decode()
            else:
                raw = (headers.get(b"authorization") or b"").decode()
                bearer = None
                if raw.startswith("Bearer: "):
                    bearer = raw.removeprefix("Bearer: ").strip() or None
                    if bearer:
                        raw_headers = [
                            (name, value)
                            for name, value in raw_headers
                            if name.lower() != b"authorization"
                        ]
                        raw_headers.append((b"authorization", f"Bearer {bearer}".encode()))
                        scope = {**scope, "headers": raw_headers}
                elif raw.startswith("Bearer "):
                    bearer = raw.removeprefix("Bearer ").strip() or None
                if bearer:
                    if oauth_provider:
                        access = await oauth_provider.load_access_token(bearer)
                        pat = oauth_provider.get_pat_for_access_token(bearer)
                        token = pat if pat else bearer
                        if access is not None:
                            from src.core.auth.scopes import (
                                principal_for_oauth,
                                resolve_token_identity,
                            )

                            auth_scopes_var.set(tuple(access.scopes or ()))
                            if access.client_id == "brainpat":
                                principal, scopes = resolve_token_identity(token)
                                auth_principal_var.set(principal)
                                if scopes:
                                    auth_scopes_var.set(tuple(scopes))
                            else:
                                auth_principal_var.set(
                                    principal_for_oauth(access.client_id or "mcp")
                                )
                    else:
                        token = bearer
            auth_token_var.set(token)
            if token and auth_principal_var.get() is None:
                from src.core.auth.scopes import resolve_token_identity

                principal, scopes = resolve_token_identity(token)
                auth_principal_var.set(principal)
                if auth_scopes_var.get() is None:
                    auth_scopes_var.set(tuple(scopes))
        await self.app(scope, receive, send)


async def _health(_request):
    from src.core.read_replica.mode import engine_role

    return JSONResponse(
        {"status": "ok", "role": engine_role(), "service": "brainapi-mcp"},
        status_code=200,
    )


async def _ready(_request):
    return await _health(_request)


async def _mcp_info(_request):
    body = {
        "service": "brainapi-mcp",
        "streamable_http": True,
        "path": "/mcp",
    }
    if oauth_provider:
        body["oauth"] = True
        body["oauth_consent_path"] = "/mcp-oauth/consent"
    return JSONResponse(body, status_code=200)


_oauth_introspect = make_introspect_handler(lambda: oauth_provider)


_custom_routes = [
    Route("/", _health, methods=["GET"]),
    Route("/health", _health, methods=["GET"]),
    Route("/ready", _ready, methods=["GET"]),
    Route("/mcp", _mcp_info, methods=["GET"]),
    Route("/mcp/info", _mcp_info, methods=["GET"]),
    Route("/internal/mcp-oauth/introspect", _oauth_introspect, methods=["POST"]),
]
app = Starlette(
    routes=_custom_routes + [Mount("/", app=_mcp_app)],
    middleware=[
        Middleware(TraceMiddleware, service_name="brainapi-mcp"),
        Middleware(DatabaseOutageMiddleware),
        Middleware(ScopedTransport),
        Middleware(AuthContextMiddleware),
    ],
    lifespan=_lifespan,
)
