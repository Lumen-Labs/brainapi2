"""Track incomplete optional search stages without changing their fallback behavior."""

from contextvars import ContextVar

# asyncio.to_thread copies the context; share only the per-request marker.
partial_search: ContextVar[list[bool] | None] = ContextVar("partial_search", default=None)


def mark_partial() -> None:
    marker = partial_search.get()
    if marker is not None:
        marker.append(True)
