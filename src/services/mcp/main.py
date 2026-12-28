"""
File: /main.py
Project: mcp
Created Date: Tuesday February 10th 2026
Author: Christian Nonis <alch.infoemail@gmail.com>
-----
Last Modified: Sunday February 22nd 2026 5:21:48 pm
Modified By: Christian Nonis <alch.infoemail@gmail.com>
-----
"""

import asyncio
import html
import inspect
import json
import os
import re
from contextvars import ContextVar
from functools import wraps
from typing import Any
from urllib.parse import urlsplit

from mcp.server import FastMCP
from mcp.types import CallToolResult, TextContent
from pydantic_core import to_json
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
from pydantic import AnyHttpUrl, AnyUrl
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse

from src.core.instances import (
    data_adapter,
    embeddings_adapter,
    graph_adapter,
    vector_store_adapter,
)
from src.core.backups.fence import BrainFenced, write_access
from src.core.auth.scopes import (
    CONFLICTS_LLM_SCOPE,
    DEFAULT_SCOPE,
    VERIFICATION_PERMISSION_DENIED,
    VERIFICATION_SCOPE,
    grantable_oauth_scopes,
    has_conflicts_llm_scope,
    has_verification_scope,
    resolve_token_identity,
)
from src.core.verification.facts import (
    filter_raw_operation_result,
    verification_scope,
)
from src.core.verification.service import (
    FactNotFound,
    apply_verification_action,
    get_fact_record,
    list_fact_records,
    require_state,
)
from src.services.mcp.intent_tools import SERVER_INSTRUCTIONS, register_intent_tools
from src.services.mcp.oauth_provider import BrainapiMcpOAuthProvider
from src.services.mcp.prompt import HISTORY_NAVIGATION_GUIDE
from src.services.mcp.errors import McpToolError, raise_if_tool_error_result
from src.services.mcp.public_brains import search_public_brains_sync
from src.services.mcp.urls import configured_url, mcp_resource_url, public_base_url
from src.services.mcp.utils import guard_brainpat
from src.services.mcp.conflicts import (
    conflict_report_tool,
    dismiss_conflict_tool,
    read_brain_settings,
    read_conflict,
    read_conflicts,
    reopen_conflict_tool,
    resolve_conflict_tool,
    update_brain_settings_tool,
)
from src.services.mcp.versions import (
    invalidated_hops,
    read_changelog,
    read_changelogs,
    read_source_versions,
)
from src.utils.vector_search import VectorSearchFacade

auth_token_var: ContextVar[str | None] = ContextVar("auth_token", default=None)


def _require_brain_access(brain_id: str) -> None:
    if not guard_brainpat(auth_token_var.get(), brain_id):
        raise McpToolError("Unauthorized")

auth_scopes_var: ContextVar[tuple[str, ...] | None] = ContextVar(
    "auth_scopes", default=None
)
auth_principal_var: ContextVar[str | None] = ContextVar("auth_principal", default=None)
vector_search = VectorSearchFacade(vector_store_adapter)

_hosted_oauth_issuer = configured_url(os.getenv("MCP_HOSTED_OAUTH_ISSUER_URL"))
_oauth_issuer = (
    _hosted_oauth_issuer
    or configured_url(os.getenv("MCP_OAUTH_ISSUER_URL"))
    or public_base_url()
)
_oauth_resource = mcp_resource_url(
    _oauth_issuer, os.getenv("MCP_RESOURCE_SERVER_URL")
)

_oauth_scopes = [
    s for s in os.getenv("MCP_OAUTH_SCOPES", DEFAULT_SCOPE).strip().split() if s
]
if not _oauth_scopes:
    _oauth_scopes = [DEFAULT_SCOPE]
_default_oauth_scopes = [
    scope
    for scope in _oauth_scopes
    if scope not in {VERIFICATION_SCOPE, CONFLICTS_LLM_SCOPE}
]
if not _default_oauth_scopes:
    _default_oauth_scopes = [DEFAULT_SCOPE]
_valid_oauth_scopes = list(
    dict.fromkeys(
        [
            *_oauth_scopes,
            *_default_oauth_scopes,
            VERIFICATION_SCOPE,
            CONFLICTS_LLM_SCOPE,
        ]
    )
)

_access_ttl = int(os.getenv("MCP_OAUTH_ACCESS_TOKEN_TTL", "3600"))
_refresh_ttl_raw = os.getenv("MCP_OAUTH_REFRESH_TOKEN_TTL", "").strip()
_refresh_ttl = int(_refresh_ttl_raw) if _refresh_ttl_raw else None
_code_ttl = int(os.getenv("MCP_OAUTH_AUTH_CODE_TTL", "600"))
_chatgpt_only = bool(_hosted_oauth_issuer) or os.getenv("MCP_OAUTH_CHATGPT_ONLY") == "true"

oauth_provider: BrainapiMcpOAuthProvider | None = None
if _oauth_issuer:
    def _pat_scope_resolver(pat: str):
        _principal, scopes = resolve_token_identity(pat)
        return scopes

    oauth_provider = BrainapiMcpOAuthProvider(
        issuer_url=_oauth_issuer,
        resource_server_url=_oauth_resource,
        valid_scopes=_valid_oauth_scopes,
        default_scopes=_default_oauth_scopes,
        access_token_ttl_seconds=_access_ttl,
        refresh_token_ttl_seconds=_refresh_ttl,
        auth_code_ttl_seconds=_code_ttl,
        pat_scope_resolver=_pat_scope_resolver,
        chatgpt_only=_chatgpt_only,
        credential_secret=os.getenv("BRAINPAT_TOKEN"),
    )
    _doc_url = os.getenv("MCP_OAUTH_SERVICE_DOCUMENTATION_URL", "").strip()
    mcp = FastMCP(
        "brainapi-mcp",
        instructions=SERVER_INSTRUCTIONS,
        stateless_http=True,
        host="0.0.0.0",
        auth_server_provider=oauth_provider,
        auth=AuthSettings(
            issuer_url=AnyHttpUrl(_oauth_issuer),
            resource_server_url=AnyHttpUrl(_oauth_resource),
            service_documentation_url=AnyHttpUrl(_doc_url) if _doc_url else None,
            client_registration_options=ClientRegistrationOptions(
                enabled=True,
                valid_scopes=_valid_oauth_scopes,
                default_scopes=_default_oauth_scopes,
            ),
        ),
    )
else:
    mcp = FastMCP(
        "brainapi-mcp",
        instructions=SERVER_INSTRUCTIONS,
        stateless_http=True,
        host="0.0.0.0",
    )

register_intent_tools(mcp)


_CONSENT_HOST = re.compile(r"^[A-Za-z0-9.-]+(?::\d{1,5})?$")


def _consent_headers(redirect_uri=None):
    actions = ["'self'"]
    origins = []
    if redirect_uri:
        parsed = urlsplit(str(redirect_uri))
        if (
            parsed.scheme in {"http", "https"}
            and parsed.netloc
            and not parsed.username
            and _CONSENT_HOST.fullmatch(parsed.netloc)
        ):
            origins.append(f"{parsed.scheme}://{parsed.netloc}")
    if _chatgpt_only:
        origins.append("https://chatgpt.com")
    for origin in origins:
        if origin not in actions:
            actions.append(origin)
    return {
        "Cache-Control": "no-store",
        "Content-Security-Policy": (
            "default-src 'none'; form-action "
            + " ".join(actions)
            + "; frame-ancestors 'none'; base-uri 'none'"
        ),
        "Referrer-Policy": "same-origin",
    }


async def _mcp_oauth_consent(request: Request) -> HTMLResponse | RedirectResponse:
    if oauth_provider is None:
        return HTMLResponse("OAuth is not configured.", status_code=404, headers=_consent_headers())
    if request.method == "GET":
        request_id = request.query_params.get("request_id", "")
        pending = oauth_provider.consent_request(request_id)
        if not pending:
            return HTMLResponse("Start a new connection in your MCP app.", status_code=400, headers=_consent_headers())
        form = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Authorize BrainAPI MCP</title></head>
<body>
<h1>Connect to BrainAPI</h1>
<p>Enter the access key for the brain you want to connect. This authorizes your MCP app to use that brain.</p>
<form method="post" action="/mcp-oauth/consent">
<input type="hidden" name="request_id" value="{html.escape(request_id)}">
<label for="brainpat">BrainPAT</label>
<input id="brainpat" name="brainpat" type="password" autocomplete="off" required>
<button type="submit">Authorize</button>
</form>
</body></html>"""
        return HTMLResponse(form, headers=_consent_headers(pending.get("redirect_uri")))

    if request.headers.get("origin") != _oauth_issuer.rstrip("/"):
        return HTMLResponse("Invalid consent origin.", status_code=403, headers=_consent_headers())
    form = await request.form()
    request_id = str(form.get("request_id") or "")
    pending = oauth_provider.consent_request(request_id)
    if not pending:
        return HTMLResponse("Start a new connection in your MCP app.", status_code=400, headers=_consent_headers())

    brainpat = str(form.get("brainpat") or "").strip()
    if not brainpat or not isinstance(await asyncio.to_thread(guard_brainpat, brainpat), str):
        return HTMLResponse("Enter a valid brain access key.", status_code=401, headers=_consent_headers(pending.get("redirect_uri")))
    pending = oauth_provider.consent_request(request_id, consume=True)
    if not pending:
        return HTMLResponse("Start a new connection in your MCP app.", status_code=400, headers=_consent_headers())

    client = await oauth_provider.get_client(pending["client_id"])
    if not client:
        return HTMLResponse("Unknown client", status_code=400, headers=_consent_headers())
    _principal, pat_scopes = resolve_token_identity(brainpat)
    requested_scopes = (
        pending["scope"].split() if pending.get("scope", "").strip() else list(_default_oauth_scopes)
    )
    scopes = grantable_oauth_scopes(
        requested_scopes,
        pat_scopes,
        valid_scopes=_valid_oauth_scopes,
    )
    try:
        ru = AnyUrl(pending["redirect_uri"])
        ru = client.validate_redirect_uri(ru)
    except Exception:
        return HTMLResponse("Invalid redirect_uri", status_code=400, headers=_consent_headers(pending.get("redirect_uri")))
    code = oauth_provider.issue_auth_code(
        client_id=pending["client_id"],
        redirect_uri=ru,
        redirect_uri_provided_explicitly=pending["redirect_uri_provided_explicitly"] == "1",
        code_challenge=pending["code_challenge"],
        scopes=scopes,
        resource=pending.get("resource"),
        state=pending.get("state"),
        brainpat=brainpat,
    )
    url = oauth_provider.redirect_after_consent(
        redirect_uri=pending["redirect_uri"], code=code, state=pending.get("state")
    )
    return RedirectResponse(url, status_code=303, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


if oauth_provider:
    mcp.custom_route("/mcp-oauth/consent", methods=["GET", "POST"])(_mcp_oauth_consent)


@mcp.tool()
def get_search_operation_instructions(message: str) -> str:
    """
    This tool will provide instructions on how to use the search_memory tool.
    """
    backend_type = graph_adapter.graphdb_type
    backend_desc = graph_adapter.graphdb_description
    return f"""
    Graph backend: {backend_type}
    {backend_desc}

    Recommended workflow:
    1. brainapi_recall — what's true now or as of a date
    2. brainapi_check — is a claim still true
    3. brainapi_remember / brainapi_correct — write or correct a fact
    4. search_semantically — when you do not know node UUIDs or exact names
    5. traverse_graph — multi-hop expansion with filters (preferred over hand-written queries)
    6. search_memory — ad-hoc read queries not covered by traverse_graph

    {HISTORY_NAVIGATION_GUIDE}

    traverse_graph parameters:
    - brain_id (required)
    - start_uuid OR (start_name + start_labels)
    - depth (1-5, default 2)
    - rel_types (optional list of relationship type names)
    - node_labels (optional list of node label filters)
    - direction: in | out | both (default both)
    - limit (1-100, default 50)

    search_memory parameters:
    - db_query: read-only graph query ({("SQL SELECT/WITH" if "postgresql" in backend_type else "Cypher")})
    - brain_id: the brain to search in
    """


def _retrieval_tool_result(
    raw: Any,
    *,
    list_key: str | None = None,
    total_key: str | None = None,
    paged: bool = False,
    exact_source: bool = False,
) -> CallToolResult:
    """Add status without changing the existing text or result payloads."""
    value = raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            pass
    facts = value.get(list_key) if isinstance(value, dict) and list_key else value
    if exact_source and isinstance(facts, list):
        no_match = not any(
            row.get("current") or row.get("previous_total")
            for row in facts if isinstance(row, dict)
        )
    else:
        no_match = None
    if isinstance(value, dict) and (value.get("degraded") or value.get("partial")):
        no_match = None
    elif isinstance(value, dict) and total_key and type(value.get(total_key)) is int:
        no_match = value[total_key] == 0
    elif not exact_source and isinstance(facts, (list, tuple)) and (facts or not paged):
        no_match = not facts
    payload = dict(value) if isinstance(value, dict) else {"results": value}
    payload = json.loads(to_json(payload, fallback=str))
    payload["no_match"] = no_match
    def text_blocks(item: Any) -> list[TextContent]:
        if item is None:
            return []
        if isinstance(item, (list, tuple)):
            return [block for element in item for block in text_blocks(element)]
        body = item if isinstance(item, str) else to_json(item, fallback=str, indent=2).decode()
        return [TextContent(type="text", text=body)]

    content = text_blocks(raw)
    if no_match is True:
        content.append(TextContent(type="text", text="No matching facts."))
    return CallToolResult(content=content, structuredContent=payload)


def _traverse_graph_sync(
    brain_id: str,
    start_uuid: str,
    start_name: str,
    start_labels: list[str] | None,
    depth: int,
    rel_types: list[str] | None,
    node_labels: list[str] | None,
    direction: str,
    limit: int,
    include_rejected: bool,
) -> Any:
    try:
        _require_brain_access(brain_id)
        return _traversal_data(
            brain_id, start_uuid, start_name, start_labels, depth, rel_types,
            node_labels, direction, limit, include_rejected,
        )
    except McpToolError:
        raise
    except Exception as e:
        raise McpToolError(f"Error traversing graph: {e}") from e


def _traversal_data(
    brain_id: str,
    start_uuid: str,
    start_name: str,
    start_labels: list[str] | None,
    depth: int,
    rel_types: list[str] | None,
    node_labels: list[str] | None,
    direction: str,
    limit: int,
    include_rejected: bool = False,
) -> Any:
    if direction not in {"in", "out", "both"}:
        raise McpToolError("Error: direction must be in, out, or both")
    with verification_scope(include_rejected=include_rejected):
        result = graph_adapter.traverse_graph(
            brain_id=brain_id,
            start_uuid=start_uuid or None,
            start_name=start_name or None,
            start_labels=start_labels,
            depth=depth,
            rel_types=rel_types,
            node_labels=node_labels,
            direction=direction,
            limit=limit,
        )
    if isinstance(result, dict) and isinstance(result.get("hops"), list):
        result["invalidated"] = invalidated_hops(result["hops"])
    return json.dumps(result, default=str)


@mcp.tool()
async def traverse_graph(
    brain_id: str,
    start_uuid: str = "",
    start_name: str = "",
    start_labels: list[str] | None = None,
    depth: int = 2,
    rel_types: list[str] | None = None,
    node_labels: list[str] | None = None,
    direction: str = "both",
    limit: int = 50,
    include_rejected: bool = False,
) -> CallToolResult:
    """
    Traverse the knowledge graph from a starting node up to N hops with optional filters.
    Prefer this over search_memory for multi-hop exploration.

    The result keeps every hop and also lists superseded relationships in invalidated.
    Provide start_uuid, or both start_name and start_labels to identify the start node.
    Rejected facts are excluded unless include_rejected is true.
    """
    raw = await asyncio.to_thread(
        _traverse_graph_sync,
        brain_id,
        start_uuid,
        start_name,
        start_labels,
        depth,
        rel_types,
        node_labels,
        direction,
        limit,
        include_rejected,
    )
    return _retrieval_tool_result(raw, list_key="hops")


def _search_memory_sync(
    db_query: str, brain_id: str, include_rejected: bool
) -> Any:
    try:
        _require_brain_access(brain_id)
        result = graph_adapter.execute_operation(db_query, brain_id)
        if isinstance(result, str) and result.startswith("Error"):
            raise McpToolError(result)
        if include_rejected or not isinstance(result, str):
            return result
        try:
            payload = json.loads(result)
        except (TypeError, ValueError, json.JSONDecodeError):
            return result
        filtered = filter_raw_operation_result(
            payload, include_rejected=include_rejected
        )
        if isinstance(filtered, str):
            return filtered
        return json.dumps(filtered, default=str)
    except McpToolError:
        raise
    except Exception as e:
        raise McpToolError(f"Error executing graph operation: {e}") from e


@mcp.tool()
async def search_memory(
    db_query: str, brain_id: str, include_rejected: bool = False
) -> CallToolResult:
    """
    Search the brain for memories and information.
    This tool will search into the knowledge graph using the active graph backend query language.

    Rejected facts are dropped from result rows that contain graph entities with
    verification_state=rejected, unless include_rejected is true. Aggregations
    and rows with no graph entities are not verification-filtered.

    Input must be a JSON object with the following fields:
    - db_query: str: read-only graph query (Cypher on Neo4j, SQL on PostgreSQL).
      Neo4j runs this in a READ transaction on the selected brain only, with a
      timeout and result cap. Writes, DELETE, USE, CALL dbms.*, LOAD CSV,
      CALL apoc.*, and database admin are rejected.
    - brain_id: str: the brain to search in.
    - include_rejected: bool: keep rejected facts in raw rows (default false).
    """
    raw = await asyncio.to_thread(
        _search_memory_sync, db_query, brain_id, include_rejected
    )
    return _retrieval_tool_result(raw, list_key="records")


def _search_semantically_sync(
    query: str,
    brain_id: str,
    include_rejected: bool,
    as_of: str | None = None,
    include_validity_unknown: bool = False,
) -> Any:
    try:
        _require_brain_access(brain_id)
        return _semantic_data(query, brain_id, include_rejected, as_of, include_validity_unknown)
    except McpToolError:
        raise
    except Exception as e:
        raise McpToolError(f"Error executing graph operation: {e}") from e


def _semantic_data(
    query: str,
    brain_id: str,
    include_rejected: bool = False,
    as_of: str | None = None,
    include_validity_unknown: bool = False,
) -> Any:
    from src.core.saving.validity import (
        InvalidAsOf,
        VALIDITY_UNKNOWN,
        VALIDITY_VALID,
        dedupe_unknown_items,
        format_instant,
        optional_instant,
        predicate_validity_status,
        unknown_fact,
        unknown_relationship_id,
    )
    from src.services.api.constants.requests import jsonable_graph_value
    try:
        as_of_dt = optional_instant(as_of)
    except InvalidAsOf as exc:
        raise McpToolError(f"Error: {exc}") from exc
    query_embedding = embeddings_adapter.embed_text(query)
    data_vectors = vector_search.search_nodes(
        query_embedding.embeddings,
        brain_id=brain_id,
        k=5,
    )
    as_of_stamp = format_instant(as_of_dt) if as_of_dt is not None else None
    seed_uuids = [v.metadata.get("uuid") for v in data_vectors]
    with verification_scope(include_rejected=include_rejected):
        try:
            triplets = graph_adapter.get_event_centric_neighbors(
                seed_uuids, brain_id=brain_id, as_of=as_of_stamp
            )
        except TypeError:
            triplets = graph_adapter.get_event_centric_neighbors(
                seed_uuids, brain_id=brain_id
            )
    if as_of_dt is None:
        return triplets
    kept = []
    unknown_items: list[dict[str, Any]] = []
    for triple in triplets or []:
        if not isinstance(triple, (list, tuple)) or len(triple) < 4:
            kept.append(triple)
            continue
        rel = triple[1]
        rel2 = triple[3]
        status_r = predicate_validity_status(rel, as_of_dt)
        status_r2 = predicate_validity_status(rel2, as_of_dt)
        if status_r == VALIDITY_UNKNOWN or status_r2 == VALIDITY_UNKNOWN:
            unknown_items.append(
                unknown_fact(
                    target="relationship",
                    item_id=unknown_relationship_id(
                        rel, rel2, status_r, status_r2
                    ),
                    payload=jsonable_graph_value(triple),
                )
            )
            continue
        if status_r != VALIDITY_VALID or status_r2 != VALIDITY_VALID:
            continue
        kept.append(triple)
    unknown_items = dedupe_unknown_items(unknown_items)
    envelope: dict[str, Any] = {
        "results": kept,
        "validity_unknown_count": len(unknown_items),
    }
    if include_validity_unknown:
        envelope["validity_unknown"] = unknown_items
    return envelope


@mcp.tool()
async def search_semantically(
    query: str,
    brain_id: str,
    include_rejected: bool = False,
    as_of: str | None = None,
    include_validity_unknown: bool = False,
) -> CallToolResult:
    """
    Search information semantically, given a query and a brain to search in,
    this tool will return a list of graph nodes that are semantically related to the query.

    This tool is useful to search into the graph for information without knowing names or labels.

    Input must be a JSON object with the following fields:
    - query: str: the query to search for.
    - brain_id: str: the brain to search in.
    - include_rejected: bool: include expert-rejected facts (default false).
    - as_of: str ISO-8601 (optional): return the knowledge state valid at that instant.
    - include_validity_unknown: bool: when as_of is set, include undated facts
      in validity_unknown (default false).
    """
    raw = await asyncio.to_thread(
        _search_semantically_sync,
        query,
        brain_id,
        include_rejected,
        as_of,
        include_validity_unknown,
    )
    return _retrieval_tool_result(raw, list_key="results")


def _list_brains_sync() -> list[str] | str:
    brain_key = guard_brainpat(auth_token_var.get())
    if not brain_key:
        raise McpToolError("Unauthorized")
    if type(brain_key) == str:
        return [brain_key]
    brains = data_adapter.get_brains_list()
    return [brain.name_key for brain in brains]


@mcp.tool()
async def list_brains() -> list[str] | str:
    """
    This tool lists all the brains/memory stores available
    """
    return await asyncio.to_thread(_list_brains_sync)


@mcp.tool()
async def search_public_brains(
    q: str = "",
    tag: str = "",
    cursor: str = "",
    limit: int = 20,
) -> CallToolResult:
    """
    Search listed public brains by name, description, or tags.

    Calls the public Hub catalog and returns items and nextCursor with a nullable no_match flag.
    Each item has slug, title, description, tags, ownerTeamName, and href.
    Live public listings only. No private brain data. Catalog search is not billed.
    """
    raw = await asyncio.to_thread(
        search_public_brains_sync, q, tag, cursor, limit
    )
    return _retrieval_tool_result(raw, list_key="items", paged=bool(cursor))


def _current_principal_and_scopes() -> tuple[str | None, tuple[str, ...] | list[str]]:
    scopes = auth_scopes_var.get()
    principal = auth_principal_var.get()
    if scopes is None or not principal:
        resolved_principal, resolved_scopes = resolve_token_identity(auth_token_var.get())
        principal = principal or resolved_principal
        if scopes is None:
            scopes = resolved_scopes
    return principal, scopes or ()


def _require_verification_actor() -> str | None:
    principal, scopes = _current_principal_and_scopes()
    if not has_verification_scope(scopes):
        return None
    return principal


def _paused_during_backup(fn):
    signature = inspect.signature(fn)

    @wraps(fn)
    def paused(*args, **kwargs):
        brain_id = signature.bind(*args, **kwargs).arguments["brain_id"]
        try:
            with write_access(brain_id):
                return fn(*args, **kwargs)
        except BrainFenced as exc:
            raise McpToolError(f"Error: {exc}") from exc

    return paused


@_paused_during_backup
def _mutate_fact_sync(
    action: str,
    fact_id: str,
    brain_id: str,
    verification_source: str,
    note: str,
) -> Any:
    try:
        _require_brain_access(brain_id)
        actor = _require_verification_actor()
        if not actor:
            raise McpToolError(
                f"Error: {VERIFICATION_PERMISSION_DENIED}: "
                "verification scope is required"
            )
        record = apply_verification_action(
            graph_adapter,
            fact_id=fact_id,
            brain_id=brain_id,
            action=action,  # type: ignore[arg-type]
            actor=actor,
            verification_source=verification_source or None,
            note=note or None,
        )
        if action == "verify":
            from src.core.saving.conflict_verification import (
                close_open_conflicts_for_verified_fact,
            )

            close_open_conflicts_for_verified_fact(
                data_adapter,
                brain_id,
                fact_id,
                graph=graph_adapter,
                notes=note or None,
            )
        return json.dumps(record.model_dump(mode="json"), default=str)
    except McpToolError:
        raise
    except FactNotFound:
        raise McpToolError("Fact not found")
    except Exception as e:
        detail = getattr(e, "detail", None)
        if detail:
            raise McpToolError(f"Error: {detail}") from e
        raise McpToolError(f"Error updating fact verification: {e}") from e


@mcp.tool()
async def verify_fact(
    fact_id: str,
    brain_id: str,
    verification_source: str = "",
    note: str = "",
    verified_by: str = "",
) -> Any:
    """
    Mark a fact (relationship UUID or EVENT node UUID) as verified.

    Requires the verification OAuth/PAT scope. Actor identity is taken from
    the authenticated token; verified_by is ignored.
    """
    return await asyncio.to_thread(
        _mutate_fact_sync,
        "verify",
        fact_id,
        brain_id,
        verification_source,
        note,
    )


@mcp.tool()
async def reject_fact(
    fact_id: str,
    brain_id: str,
    verification_source: str = "",
    note: str = "",
    verified_by: str = "",
) -> Any:
    """
    Mark a fact as rejected so retrieve/search/traverse hide it by default.

    Requires the verification OAuth/PAT scope. Actor identity is taken from
    the authenticated token; verified_by is ignored.
    """
    return await asyncio.to_thread(
        _mutate_fact_sync,
        "reject",
        fact_id,
        brain_id,
        verification_source,
        note,
    )


@mcp.tool()
async def reset_fact_verification(
    fact_id: str,
    brain_id: str,
    note: str = "",
    verified_by: str = "",
) -> Any:
    """
    Reset a fact back to unverified. Append-only audit history is retained.

    Requires the verification OAuth/PAT scope. Actor identity is taken from
    the authenticated token; verified_by is ignored.
    """
    return await asyncio.to_thread(
        _mutate_fact_sync,
        "reset",
        fact_id,
        brain_id,
        "",
        note,
    )


def _list_facts_sync(
    brain_id: str,
    state: str,
    include_rejected: bool,
    limit: int,
    skip: int,
    interview_id: str = "",
    topic_id: str = "",
    entity_id: str = "",
    source: str = "",
) -> Any:
    try:
        _require_brain_access(brain_id)
        normalized = require_state(state or None)
        records, total = list_fact_records(
            graph_adapter,
            brain_id,
            state=normalized,
            include_rejected=include_rejected,
            limit=limit,
            skip=skip,
            interview_id=interview_id or None,
            topic_id=topic_id or None,
            entity_id=entity_id or None,
            source=source or None,
        )
        return json.dumps(
            {
                "total": total,
                "filteredTotal": total,
                "facts": [record.model_dump(mode="json") for record in records],
            },
            default=str,
        )
    except McpToolError:
        raise
    except Exception as e:
        detail = getattr(e, "detail", None)
        if detail:
            raise McpToolError(f"Error: {detail}") from e
        raise McpToolError(f"Error listing facts: {e}") from e


@mcp.tool()
async def list_facts_by_verification(
    brain_id: str,
    state: str = "",
    include_rejected: bool = False,
    limit: int = 50,
    skip: int = 0,
    interview_id: str = "",
    topic_id: str = "",
    entity_id: str = "",
    source: str = "",
) -> CallToolResult:
    """
    List facts in a brain filtered by verification state:
    unverified, verified, or rejected. Default listing hides rejected facts
    unless include_rejected is true or state is rejected. Optional interview_id,
    topic_id, entity_id, and source filters are applied before pagination.
    """
    raw = await asyncio.to_thread(
        _list_facts_sync,
        brain_id,
        state,
        include_rejected,
        limit,
        skip,
        interview_id,
        topic_id,
        entity_id,
        source,
    )
    return _retrieval_tool_result(raw, list_key="facts", total_key="total", paged=bool(skip))


def _get_fact_sync(fact_id: str, brain_id: str) -> Any:
    try:
        _require_brain_access(brain_id)
        record = get_fact_record(graph_adapter, fact_id, brain_id)
        return json.dumps(record.model_dump(mode="json"), default=str)
    except McpToolError:
        raise
    except FactNotFound:
        raise McpToolError("Fact not found")
    except Exception as e:
        raise McpToolError(f"Error reading fact verification: {e}") from e


@mcp.tool()
async def get_fact_verification(
    fact_id: str,
    brain_id: str,
) -> Any:
    """
    Get the current verification state, verifier info, and append-only audit
    history for a fact.
    """
    return await asyncio.to_thread(_get_fact_sync, fact_id, brain_id)


def _string_list(value: Any) -> list[str] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.split(",") if part.strip()]
        return parts or None
    if isinstance(value, list):
        parts = [str(part).strip() for part in value if str(part).strip()]
        return parts or None
    return None


def _list_changelogs_sync(
    brain_id: str,
    query_text: str,
    types: Any,
    limit: int,
    skip: int,
    since: str,
    until: str,
) -> Any:
    result = read_changelogs(
        data_adapter,
        brain_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        query_text=query_text or None,
        types=_string_list(types),
        limit=limit,
        skip=skip,
        since=since or None,
        until=until or None,
        graph=graph_adapter,
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def list_changelogs(
    brain_id: str,
    query_text: str = "",
    types: list[str] | None = None,
    limit: int = 10,
    skip: int = 0,
    since: str = "",
    until: str = "",
) -> Any:
    """
    List graph changelog entries for a brain, newest first.

    Optional query_text matches the stored change. Optional types restrict the page
    to relationship_created, relationship_deprecated, node_properties_updated,
    or relationship_properties_updated. Optional since/until ISO-8601 datetimes
    return added, superseded, and invalidated facts in that window.
    """
    return await asyncio.to_thread(
        _list_changelogs_sync,
        brain_id,
        query_text,
        types,
        limit,
        skip,
        since,
        until,
    )


def _get_changelog_sync(brain_id: str, changelog_id: str) -> Any:
    result = read_changelog(
        data_adapter,
        brain_id,
        changelog_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def get_changelog(brain_id: str, id: str = "") -> Any:
    """
    Read one graph changelog entry by id.
    """
    return await asyncio.to_thread(_get_changelog_sync, brain_id, id)


def _embed_query(text: str) -> Any:
    return embeddings_adapter.embed_text(text)


def _search_passages(vector: Any, brain_id: str) -> Any:
    return vector_search.search_data(vector, brain_id=brain_id, k=10)


def _list_source_versions_sync(
    brain_id: str,
    source_key: str,
    query: str,
    limit: int,
    skip: int,
) -> Any:
    result = read_source_versions(
        data_adapter,
        brain_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        source_key=source_key,
        query=query,
        limit=limit,
        skip=skip,
        embed=_embed_query,
        search=_search_passages,
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def list_source_versions(
    brain_id: str,
    source_key: str = "",
    query: str = "",
    limit: int = 10,
    skip: int = 0,
) -> CallToolResult:
    """
    Read the current copy and previous copies of a source.

    Pass source_key when it is known. Otherwise pass a query; passage search
    only discovers the source key, then every stored copy for that key is returned.
    Use skip to page previous copies (source_key) or discovered keys (query).
    """
    raw = await asyncio.to_thread(
        _list_source_versions_sync,
        brain_id,
        source_key,
        query,
        limit,
        skip,
    )
    return _retrieval_tool_result(
        raw, list_key="sources", total_key="total", paged=bool(skip), exact_source=bool(source_key.strip()),
    )


def _list_conflicts_sync(
    brain_id: str,
    status: str,
    source: str,
    subject: str,
    since: str,
    until: str,
    limit: int,
    skip: int,
) -> Any:
    result = read_conflicts(
        data_adapter,
        brain_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        status=status or None,
        source=source or None,
        subject=subject or None,
        since=since or None,
        until=until or None,
        limit=limit,
        skip=skip,
        graph=graph_adapter,
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def list_conflicts(
    brain_id: str,
    status: str = "",
    source: str = "",
    subject: str = "",
    since: str = "",
    until: str = "",
    limit: int = 10,
    skip: int = 0,
) -> Any:
    """
    List cross-source fact conflicts for a brain.
    """
    return await asyncio.to_thread(
        _list_conflicts_sync,
        brain_id,
        status,
        source,
        subject,
        since,
        until,
        limit,
        skip,
    )


def _get_conflict_sync(brain_id: str, conflict_id: str) -> Any:
    result = read_conflict(
        data_adapter,
        brain_id,
        conflict_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        graph=graph_adapter,
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def get_conflict(brain_id: str, id: str = "") -> Any:
    """
    Read one conflict with full provenance for both sides.
    """
    return await asyncio.to_thread(_get_conflict_sync, brain_id, id)


@_paused_during_backup
def _resolve_conflict_sync(
    brain_id: str,
    conflict_id: str,
    winning_fact_id: str,
    notes: str,
    method: str,
) -> Any:
    principal, scopes = _current_principal_and_scopes()
    result = resolve_conflict_tool(
        data_adapter,
        brain_id,
        conflict_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        winning_fact_id=winning_fact_id or None,
        notes=notes or None,
        method=method or "manual",
        graph=graph_adapter,
        actor=principal,
        has_verification=has_verification_scope(scopes),
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def resolve_conflict(
    brain_id: str,
    id: str = "",
    winning_fact_id: str = "",
    notes: str = "",
    method: str = "manual",
) -> Any:
    """
    Resolve a conflict. Pass winning_fact_id to choose a side; method=verified_side
    verifies the winner and rejects the other side via the fact verification API.
    """
    return await asyncio.to_thread(
        _resolve_conflict_sync, brain_id, id, winning_fact_id, notes, method
    )


@_paused_during_backup
def _dismiss_conflict_sync(brain_id: str, conflict_id: str, notes: str) -> Any:
    principal, scopes = _current_principal_and_scopes()
    result = dismiss_conflict_tool(
        data_adapter,
        brain_id,
        conflict_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        notes=notes or None,
        actor=principal,
        has_verification=has_verification_scope(scopes),
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def dismiss_conflict(brain_id: str, id: str = "", notes: str = "") -> Any:
    """
    Dismiss a conflict without choosing a winning fact.
    """
    return await asyncio.to_thread(_dismiss_conflict_sync, brain_id, id, notes)


@_paused_during_backup
def _reopen_conflict_sync(brain_id: str, conflict_id: str, notes: str) -> Any:
    principal, scopes = _current_principal_and_scopes()
    result = reopen_conflict_tool(
        data_adapter,
        brain_id,
        conflict_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        notes=notes or None,
        actor=principal,
        graph=graph_adapter,
        has_verification=has_verification_scope(scopes),
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def reopen_conflict(brain_id: str, id: str = "", notes: str = "") -> Any:
    """
    Reopen a dismissed or resolved conflict. Does not change fact verification.
    """
    return await asyncio.to_thread(_reopen_conflict_sync, brain_id, id, notes)


def _conflict_report_sync(
    brain_id: str,
    status: str,
    source: str,
    subject: str,
    since: str,
    until: str,
    fmt: str,
    limit: int,
) -> Any:
    result = conflict_report_tool(
        data_adapter,
        brain_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        status=status or None,
        source=source or None,
        subject=subject or None,
        since=since or None,
        until=until or None,
        fmt=fmt or "json",
        limit=limit,
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def conflict_report(
    brain_id: str,
    status: str = "",
    source: str = "",
    subject: str = "",
    since: str = "",
    until: str = "",
    format: str = "json",
    limit: int = 200,
) -> Any:
    """
    Conflict report with summary counts and per-conflict details.
    """
    return await asyncio.to_thread(
        _conflict_report_sync,
        brain_id,
        status,
        source,
        subject,
        since,
        until,
        format,
        limit,
    )


def _get_brain_settings_sync(brain_id: str) -> Any:
    result = read_brain_settings(
        data_adapter,
        brain_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def get_brain_settings(brain_id: str) -> Any:
    """
    Read this brain's settings, including ingest conflict detection
    (off, scan, or scan_llm) and name_key/pred_key backfill_status.
    """
    return await asyncio.to_thread(_get_brain_settings_sync, brain_id)


@_paused_during_backup
def _update_brain_settings_sync(brain_id: str, conflict_detect: str) -> Any:
    principal, scopes = _current_principal_and_scopes()
    result = update_brain_settings_tool(
        data_adapter,
        brain_id,
        authorized=bool(guard_brainpat(auth_token_var.get(), brain_id)),
        conflict_detect=conflict_detect,
        principal=principal,
        has_conflicts_llm=has_conflicts_llm_scope(scopes),
        scopes=scopes,
    )
    if isinstance(result, str):
        return raise_if_tool_error_result(result)
    return json.dumps(result, default=str)


@mcp.tool()
async def update_brain_settings(brain_id: str, conflict_detect: str) -> Any:
    """
    Update this brain's ingest conflict detection. conflict_detect must be
    off, scan, or scan_llm. Requires the brain's access token. scan_llm
    also requires the conflicts-llm scope (system PAT is always allowed).
    Enabling scan or scan_llm on a brain with 50,000 or more relationships
    returns a warning field; it does not block. Enabling scan or scan_llm
    auto-enqueues name_key/pred_key backfill when backfill_status is not done.
    """
    return await asyncio.to_thread(
        _update_brain_settings_sync, brain_id, conflict_detect
    )
