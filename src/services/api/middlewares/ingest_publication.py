"""Hold brain access until the downstream ASGI response has finished."""

import os

import anyio
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from src.core.saving.ingest_access_gate import BrainPublicationBusy, brain_access


# These reads power MaaS Explore. Let a brief publication finish before
# responding, while still requiring the same shared gate as other reads.
_EXPLORE_READS = frozenset({
    "/retrieve/explore/v1/overview",
    "/meta/summary",
    "/meta/entity-properties",
    "/meta/entity-labels",
    "/meta/relationships-properties",
})
_EXPLORE_PUBLICATION_WAIT_SECONDS = 2.0


class IngestPublicationMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        brain_id = scope.get("state", {}).get("brain_id")
        path = scope.get("path", "")
        task_path = path.startswith("/tasks/")
        task_control = task_path and (
            scope.get("method") == "GET" or path.endswith("/cancel")
        )
        if (
            scope["type"] != "http"
            or not brain_id
            or task_control
            or os.getenv("STAGED_INGESTION_ENABLED") != "1"
        ):
            await self.app(scope, receive, send)
            return

        wait = scope.get("method") == "GET" and path.rstrip("/") in _EXPLORE_READS
        deadline = anyio.current_time() + (_EXPLORE_PUBLICATION_WAIT_SECONDS if wait else 0)
        delay = 0.05
        while True:
            access = brain_access(brain_id)
            try:
                await run_in_threadpool(access.__enter__)
                break
            except BrainPublicationBusy:
                remaining = deadline - anyio.current_time()
                if remaining <= 0:
                    response = JSONResponse(
                        {"detail": "Brain data is being published. Try again shortly."},
                        status_code=503,
                        headers={"Retry-After": "2"},
                    )
                    await response(scope, receive, send)
                    return
                await anyio.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.2)

        try:
            await self.app(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(access.__exit__, None, None, None)
