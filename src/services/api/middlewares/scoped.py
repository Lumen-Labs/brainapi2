"""Only supported REST operations may consume a managed key."""

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import Request

from src.services.managed_keys import TASK, AccessError, authorize


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Context(_Body):
    text: str = Field(min_length=1, max_length=64000)
    max_facts: int = Field(default=40, ge=0, le=200)
    max_passages: int = Field(default=8, ge=0, le=100)
    historical_limit: int = Field(default=10, ge=0, le=100)
    apply_fact_filter: bool = True
    use_ppr: bool = True


class Search(_Body):
    query: str = Field(min_length=1, max_length=64000)
    k: int = Field(default=5, ge=1, le=200)


class Text(_Body):
    data_type: Literal["text"]
    text_data: str = Field(min_length=1)


class Document(_Body):
    data_type: Literal["json"]
    json_data: dict[str, Any]


class Ingest(_Body):
    data: Text | Document = Field(discriminator="data_type")
    skip_enrichment: bool = False
    source_timestamp: str = Field(default="", max_length=64)


POST = {
    "/ingest/": ("ingest", Ingest),
    "/retrieve/context": ("retrieve", Context),
    "/retrieve/search": ("retrieve", Search),
}


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


async def authorize_rest(request: Request, token: str) -> None:
    path = request.scope["path"]
    selectors = request.headers.getlist("x-brain-id")
    if (
        len(selectors) != 1
        or request.scope.get("query_string")
        or any(
            h in request.headers
            for h in (
                "task-identifier",
                "x-usage-context",
                "x-platform-query-settlement",
                "x-brainapi-key-auth",
                "content-encoding",
                "x-pipeline-context",
            )
        )
    ):
        raise AccessError(400)
    if request.method == "POST" and path in POST:
        operation, schema = POST[path]
        if len(request.headers.getlist("content-type")) != 1 or (
            request.headers["content-type"].partition(";")[0].strip().lower()
            != "application/json"
        ):
            raise AccessError(415)
        limit = 5 * 1024 * 1024 if operation == "ingest" else 256 * 1024
        buf = bytearray()
        async for part in request.stream():
            if len(buf) + len(part) > limit:
                raise AccessError(413)
            buf.extend(part)
        try:
            schema.model_validate(
                json.loads(buf.decode("utf-8"), object_pairs_hook=_unique)
            )
        except (ValueError, RecursionError, ValidationError):
            raise AccessError(422) from None
        # The downstream FastAPI parser must receive the exact validated bytes.
        request._body = bytes(buf)
    elif (
        request.method == "GET"
        and path.startswith("/tasks/")
        and TASK.fullmatch(path[7:])
    ):
        operation = "tasks:read"
    else:
        raise AccessError(403)
    await authorize(token, operation, selectors[0])
    request.state.brain_id = selectors[0]
    request.scope["headers"] = [
        pair
        for pair in request.scope["headers"]
        if pair[0].lower() not in {b"brainpat", b"authorization", b"cookie"}
    ]
