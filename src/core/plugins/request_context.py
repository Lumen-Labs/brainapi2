from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Iterator, Optional

_current_brain: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "brainapi_current_brain", default=None
)


def current_brain() -> Optional[str]:
    return _current_brain.get()


@contextmanager
def brain_scope(brain_id: Optional[str]) -> Iterator[None]:
    token = _current_brain.set(brain_id)
    try:
        yield
    finally:
        _current_brain.reset(token)
