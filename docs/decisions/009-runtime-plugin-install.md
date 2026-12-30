# ADR-009: Runtime installation of sandboxed plugins

## Status

Accepted — 2026-12-29. Sandboxed plugins can be added, upgraded, and removed on a running API process. In-process plugins still load only at startup.

## Date

2026-12-29

## Context

Sandboxed plugins run in their own gVisor containers. Until this change, core read `PLUGIN_SANDBOX_HOSTS` once at startup, so installing a plugin recreated the core container. The API can run more than one worker, and a reload request would reach only one of them.

## Decision

1. The node writes `/run/brainapi/plugins/desired.json` by replacing the file inside a mounted directory. The file lists generation, plugin identity, instance name, approved permissions, and hooks. It contains no URLs or secrets. Core derives the host URL from the instance name and derives each host secret as HMAC-SHA256 of `PLUGIN_HOST_SECRET` and the instance name.
2. Every API process polls that file about once a second and applies a higher generation. An invalid file, an older generation, or the same generation with different content leaves the last good state in place.
3. Each process writes its applied generation to `/tmp/brainapi-sandbox/<pid>.json`. A generation is confirmed only when every live process reports the same generation and content hash and the target plugin is active.
4. Search resolves a hook and its owner from one immutable snapshot. A second owner of the same hook name is rejected as `hook_conflict`.
5. Core accepts a host only when its manifest name, version, hooks, and routes match the approved release and it declares no permission outside that release. Effective permissions are the approved list.
6. Removing a plugin unregisters its hooks immediately. The previous instance stays reachable for broker calls already in flight for up to 60 seconds. A revocation drops it at once.
7. `PLUGIN_SANDBOX_HOSTS` remains the startup path when no desired-state file exists. Plugins whose manifest runtime is `sandboxed` are not imported into the API, MCP, or worker process. After bootstrap sets `PLUGIN_SANDBOX_STATE_DIR`, plugins whose runtime is `both` also stay out of process and load from the sandbox host.

## Consequences

- One bootstrap recreate is still required to mount the state directory and attach core to the plugin network. Later installs do not recreate core.
- The node, not core, checks the running image digest.
- In-process plugins keep the restart path.
