from __future__ import annotations

from typing import Any, Callable, Optional
from urllib.parse import quote

from brainapi_plugin_sdk.broker import BrokerClient


class SandboxUnsupportedError(RuntimeError):
    pass


class _Unsupported:
    def __init__(self, surface: str):
        self._surface = surface

    def __getattr__(self, item: str) -> Any:
        raise SandboxUnsupportedError(
            f"{self._surface}.{item} is not available to sandboxed plugins."
        )


def _require(broker: Optional[BrokerClient]) -> BrokerClient:
    if broker is None:
        raise SandboxUnsupportedError("The plugin broker is not configured.")
    return broker


class BrokerData:
    def __init__(self, broker: Optional[BrokerClient]):
        self._broker = broker

    def get_brain(self) -> dict[str, Any]:
        return _require(self._broker).request("POST", "/data/brain", json={})

    def search_passages(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        result = _require(self._broker).request("POST", "/vector/passages", json={"query": query, "k": k})
        return list(result.get("passages") or [])

    def search_entities(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        result = _require(self._broker).request("POST", "/graph/entities", json={"query": query, "k": k})
        return list(result.get("entities") or [])


class BrokerLLM:
    def __init__(self, broker: Optional[BrokerClient]):
        self._broker = broker

    def generate_text(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        body: dict[str, Any] = {"prompt": prompt}
        if max_new_tokens is not None:
            body["max_tokens"] = int(max_new_tokens)
        return str(_require(self._broker).request("POST", "/llm/small", json=body).get("text") or "")


class BrokerStorage:
    def __init__(self, broker: Optional[BrokerClient]):
        self._broker = broker

    def get(self, key: str) -> Optional[str]:
        return _require(self._broker).request("GET", f"/storage/{quote(key, safe='')}").get("value")

    def put(self, key: str, value: str) -> None:
        _require(self._broker).request("PUT", f"/storage/{quote(key, safe='')}", json={"value": value})

    def delete(self, key: str) -> bool:
        return bool(_require(self._broker).request("DELETE", f"/storage/{quote(key, safe='')}").get("deleted"))

    def keys(self) -> list[str]:
        return list(_require(self._broker).request("GET", "/storage").get("keys") or [])


class SandboxAdapters:
    def __init__(self, broker: Optional[BrokerClient]):
        self.data = BrokerData(broker)
        self.cache = _Unsupported("adapters.cache")
        self.graph = _Unsupported("adapters.graph")
        self.vector_store = _Unsupported("adapters.vector_store")
        self.llm_small = BrokerLLM(broker)
        self.llm_large = _Unsupported("adapters.llm_large")
        self.embeddings = _Unsupported("adapters.embeddings")
        self.embeddings_small = _Unsupported("adapters.embeddings_small")


class SandboxConfig:
    def __getattr__(self, item: str) -> Any:
        raise SandboxUnsupportedError(f"config.{item} is not available to sandboxed plugins.")


class PluginContext:
    def __init__(self, plugin_name: str, broker: Optional[BrokerClient] = None):
        self.plugin_name = plugin_name
        self._app = True
        self.mcp = None
        self.adapters = SandboxAdapters(broker)
        self.storage = BrokerStorage(broker)
        self.prompts = _Unsupported("prompts")
        self.config = SandboxConfig()
        self._routers: list[tuple[Any, dict[str, Any]]] = []
        self._search_rerankers: dict[str, Callable] = {}
        self._search_retrievers: dict[str, Callable] = {}

    def register_search_reranker(self, name: str, fn: Callable) -> None:
        key = str(name or "").strip().lower()
        if not key:
            raise ValueError("Reranker name is required.")
        self._search_rerankers[key] = fn

    def register_search_retriever(self, name: str, fn: Callable) -> None:
        key = str(name or "").strip().lower()
        if not key:
            raise ValueError("Retriever name is required.")
        self._search_retrievers[key] = fn

    def include_router(self, router: Any, **kwargs: Any) -> None:
        self._routers.append((router, kwargs))

    def register_mcp_tool(self, *args: Any, **kwargs: Any) -> None:
        raise SandboxUnsupportedError("MCP tools are not available to sandboxed plugins.")

    def add_middleware(self, *args: Any, **kwargs: Any) -> None:
        raise SandboxUnsupportedError("Middleware is not available to sandboxed plugins.")

    def register_event_handler(self, *args: Any, **kwargs: Any) -> None:
        raise SandboxUnsupportedError("Event handlers are not available to sandboxed plugins.")

    def on_event(self, *args: Any, **kwargs: Any) -> None:
        raise SandboxUnsupportedError("Event handlers are not available to sandboxed plugins.")
