# 009: Per-brain plugin opt-in

Status: accepted

## Context

Plugins are installed per deployment and register their routes, search hooks, MCP tools, event handlers, middleware, and Celery tasks for every brain. Managed deployments host many brains, and a brain should only be served by plugins it chose to use.

## Decision

- A brain stores `enabled_plugins` on its record.
- `PLUGIN_BRAIN_OPT_IN=1` turns enforcement on. With it off (the default), behaviour is unchanged for self-hosted deployments.
- A manifest may declare `scope: deployment` for infrastructure plugins that are always on. The default is `scope: brain`.
- Enforcement fails closed: a lookup error, an unknown brain, or a missing brain id on a surface that needs one denies the call.
- Enablement is changed only through system-PAT routes: `GET`/`PUT /system/brains/{brain}/plugins`, and `PUT`/`DELETE /system/brains/{brain}/plugins/{plugin}`.
- Each process caches the enabled set for `PLUGIN_GATE_CACHE_TTL` seconds (default 15). The API process invalidates on change, so other processes (MCP, worker) converge within the TTL.

## Enforcement surfaces

| Surface | Brain identity | Enforcement |
| --- | --- | --- |
| Plugin HTTP routes | `request.state.brain_id` set by `BrainMiddleware` | Router dependency added by `PluginContext.include_router`; 403 `PLUGIN_NOT_ENABLED`. Routers mounted with `skip_brain` carry no brain id and are not attributable. |
| Search retrievers and rerankers | `SearchRequestBody.brain_id` | Hook owner recorded at registration; checked in `_search`; 403 `PLUGIN_NOT_ENABLED`. Unknown names stay 400. |
| MCP tools | explicit `brain_id` tool argument | Tool wrapper checks the argument. A plugin tool without a `brain_id` argument is denied when opt-in is on. |
| Celery plugin tasks | first positional or `brain_id` keyword argument | `GatedTask` base installed on the worker app; task owners come from the plugin's `ROUTES`. A task without a brain id is denied when opt-in is on. |
| Event handlers | none (`startup` and `shutdown` only) | Not brain scoped. |
| Middleware | none | Rejected at load time for `scope: brain` plugins when opt-in is on. Declare `scope: deployment`. |

## Consequences

- Plugin authors who need a tool or task usable under opt-in must accept a `brain_id` argument.
- Disabling a plugin keeps its stored data. Purging on brain deletion is a plugin responsibility until broker-managed storage lands.
