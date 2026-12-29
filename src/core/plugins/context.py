from __future__ import annotations

import functools
import inspect
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from src.adapters.cache import CacheAdapter
from src.adapters.data import DataAdapter
from src.adapters.embeddings import EmbeddingsAdapter, VectorStoreAdapter
from src.adapters.graph import GraphAdapter
from src.adapters.llm import LLMAdapter
from src.core.plugins.gate import (
    SCOPE_BRAIN,
    PluginNotEnabledError,
    plugin_gate,
)
from src.core.plugins.prompts import PromptRegistry, prompt_registry

if TYPE_CHECKING:
    from fastapi import APIRouter, FastAPI
    from mcp.server import FastMCP
    from src.config import Config


class PluginAdapters:
    def __init__(
        self,
        cache: CacheAdapter,
        graph: GraphAdapter,
        data: DataAdapter,
        vector_store: VectorStoreAdapter,
        llm_small: LLMAdapter,
        llm_large: LLMAdapter,
        embeddings: EmbeddingsAdapter,
        embeddings_small: EmbeddingsAdapter,
    ):
        self.cache = cache
        self.graph = graph
        self.data = data
        self.vector_store = vector_store
        self.llm_small = llm_small
        self.llm_large = llm_large
        self.embeddings = embeddings
        self.embeddings_small = embeddings_small


class PluginContext:
    def __init__(
        self,
        adapters: PluginAdapters,
        prompts: PromptRegistry,
        config: "Config",
        app: Optional["FastAPI"] = None,
        mcp: Optional["FastMCP"] = None,
    ):
        self._app = app
        self.mcp = mcp
        self.adapters = adapters
        self.prompts = prompts
        self.config = config
        self._routers: list[tuple["APIRouter", dict[str, Any]]] = []
        self._event_handlers: dict[str, list[Callable]] = {}
        self._search_retrievers: dict[str, Callable] = {}
        self._search_rerankers: dict[str, Callable] = {}
        self.current_plugin: Optional[str] = None
        self.current_scope: str = SCOPE_BRAIN

    @contextmanager
    def bind_plugin(self, manifest: Any) -> Iterator[None]:
        previous = (self.current_plugin, self.current_scope)
        self.current_plugin = manifest.name
        self.current_scope = getattr(manifest, "scope", SCOPE_BRAIN)
        plugin_gate.register_plugin(self.current_plugin, self.current_scope)
        try:
            yield
        finally:
            self.current_plugin, self.current_scope = previous

    def _gated(self) -> bool:
        return self.current_plugin is not None and self.current_scope == SCOPE_BRAIN

    @classmethod
    def _build_adapters(cls) -> PluginAdapters:
        from src.core.instances import (
            cache_adapter,
            data_adapter,
            embeddings_adapter,
            embeddings_small_adapter,
            graph_adapter,
            llm_large_adapter,
            llm_small_adapter,
            vector_store_adapter,
        )

        return PluginAdapters(
            cache=cache_adapter,
            graph=graph_adapter,
            data=data_adapter,
            vector_store=vector_store_adapter,
            llm_small=llm_small_adapter,
            llm_large=llm_large_adapter,
            embeddings=embeddings_adapter,
            embeddings_small=embeddings_small_adapter,
        )

    @classmethod
    def from_app(cls, app: "FastAPI") -> "PluginContext":
        from src.config import config

        return cls(
            app=app,
            adapters=cls._build_adapters(),
            prompts=prompt_registry,
            config=config,
        )

    @classmethod
    def from_mcp(cls, mcp: "FastMCP") -> "PluginContext":
        from src.config import config

        return cls(
            mcp=mcp,
            adapters=cls._build_adapters(),
            prompts=prompt_registry,
            config=config,
        )

    def include_router(
        self,
        router: "APIRouter",
        skip_pat: bool = False,
        skip_brain: bool = False,
        **kwargs: Any,
    ) -> None:
        if self._app is None:
            return
        if self._gated():
            from fastapi import Depends

            kwargs["dependencies"] = [
                *(kwargs.get("dependencies") or []),
                Depends(_route_gate(self.current_plugin)),
            ]
        self._app.include_router(router, **kwargs)
        self._routers.append((router, kwargs))

        prefix = kwargs.get("prefix", "") or getattr(router, "prefix", "")
        if prefix:
            if skip_pat:
                from src.services.api.middlewares.auth import BrainPATMiddleware
                BrainPATMiddleware.excluded_prefixes.add(prefix)
            if skip_brain:
                from src.services.api.middlewares.brains import BrainMiddleware
                BrainMiddleware.excluded_prefixes.add(prefix)

    def add_middleware(self, middleware_cls: type, **kwargs: Any) -> None:
        if self._app is None:
            return
        if self._gated() and plugin_gate.required():
            raise RuntimeError(
                f"Plugin '{self.current_plugin}' registers middleware, which cannot be "
                "limited to opted-in brains. Declare 'scope: deployment' in its manifest."
            )
        self._app.add_middleware(middleware_cls, **kwargs)

    def register_mcp_tool(self, fn: Callable, **kwargs: Any) -> None:
        if self.mcp is None:
            return
        if self._gated():
            fn = _gate_mcp_tool(fn, self.current_plugin)
        self.mcp.tool(**kwargs)(fn)

    def add_event_handler(self, event: str, handler: Callable) -> None:
        self._event_handlers.setdefault(event, []).append(handler)

    def register_search_retriever(self, name: str, fn: Callable) -> None:
        from src.core.search.hooks import register_search_retriever

        register_search_retriever(name, fn, plugin=self.current_plugin)
        self._search_retrievers[name] = fn

    def register_search_reranker(self, name: str, fn: Callable) -> None:
        from src.core.search.hooks import register_search_reranker

        register_search_reranker(name, fn, plugin=self.current_plugin)
        self._search_rerankers[name] = fn


def _route_gate(plugin: str) -> Callable:
    from fastapi import HTTPException, Request

    def dependency(request) -> None:
        brain_id = getattr(request.state, "brain_id", None)
        try:
            plugin_gate.require(brain_id, plugin)
        except PluginNotEnabledError as exc:
            raise HTTPException(status_code=403, detail=exc.detail()) from exc

    dependency.__annotations__ = {"request": Request, "return": None}
    return dependency


def _gate_mcp_tool(fn: Callable, plugin: str) -> Callable:
    def check(kwargs: dict[str, Any]) -> None:
        if not plugin_gate.required():
            return
        brain_id = kwargs.get("brain_id")
        if not brain_id:
            raise PluginNotEnabledError("", plugin)
        plugin_gate.require(str(brain_id), plugin)

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any):
            check(_bound_arguments(fn, args, kwargs))
            return await fn(*args, **kwargs)

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        check(_bound_arguments(fn, args, kwargs))
        return fn(*args, **kwargs)

    return wrapper


def _bound_arguments(fn: Callable, args: tuple, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
    except TypeError:
        return dict(kwargs)
    return dict(bound.arguments)
