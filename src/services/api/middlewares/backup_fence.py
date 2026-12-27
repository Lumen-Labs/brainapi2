import anyio
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request

from src.core.backups.fence import RETRY_SECONDS, BrainFenced, fence_needed, write_access
from src.core.read_replica.mode import is_read_http_request
from src.services.api.errors import error_response


class BackupFenceMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        brain_id = scope.get("state", {}).get("brain_id")
        path = scope.get("path", "")
        if (
            scope["type"] != "http"
            or not brain_id
            or is_read_http_request(scope["method"], path)
            or path.startswith("/system/")
            or (path.startswith("/tasks/") and path.endswith("/cancel"))
            or not fence_needed()
        ):
            await self.app(scope, receive, send)
            return

        access = write_access(brain_id)
        try:
            await run_in_threadpool(access.__enter__)
        except BrainFenced:
            response = error_response(
                Request(scope),
                status_code=503,
                detail="This brain is being backed up. Try again shortly.",
                code="BRAIN_BACKUP_RUNNING",
                message="Writes to this brain are paused while it is being backed up.",
                resolution="Retry after the number of seconds in the Retry-After header.",
                headers={"Retry-After": str(RETRY_SECONDS)},
            )
            await response(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(access.__exit__, None, None, None)
