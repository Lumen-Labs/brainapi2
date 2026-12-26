# Connecting Codex CLI to BrainAPI via MCP

Recipe for pointing [Codex CLI](https://github.com/openai/codex) at a local or remote BrainAPI MCP server.

**Tested with:** Codex CLI `v0.180.0` on Linux (x86_64), against a local BrainAPI MCP server on `http://localhost:8001/mcp`.

Codex CLI talks to MCP servers over **Streamable HTTP** directly, so no stdio bridge is needed.

## Prerequisites

- BrainAPI running with its MCP server on port `8001`:

  ```bash
  make start-mcp        # or: brainapi start
  ```

  Check it is up:

  ```bash
  curl http://localhost:8001/mcp/info
  # {"service":"brainapi-mcp","streamable_http":true,"path":"/mcp"}
  ```

- A BrainPAT token. `brainapi init` generates one; it is also shown in the console
  (`http://localhost:8000/console`). The MCP server reads it from the
  `Authorization: Bearer <token>` header.

- Codex CLI installed (`npm install -g @openai/codex`, or see the
  [Codex install docs](https://developers.openai.com/codex/cli/)).

## Configure the server

Codex CLI stores MCP servers in `~/.codex/config.toml` (`%USERPROFILE%\.codex\config.toml` on
Windows, `~/.codex/config.toml` on macOS and Linux).

Add the server:

```bash
codex mcp add brainapi-local --url http://localhost:8001/mcp --bearer-token-env-var BRAINAPI_BEARER
```

That writes this block into `~/.codex/config.toml`:

```toml
[mcp_servers.brainapi-local]
url = "http://localhost:8001/mcp"
bearer_token_env_var = "BRAINAPI_BEARER"
```

`--bearer-token-env-var` keeps the token **out of the config file**: Codex reads the
value from that environment variable at request time. Put the real token in your
shell profile and export it before starting Codex:

```bash
export BRAINAPI_BEARER="your-pat-here"
```

If you prefer to paste the token straight into the config, use
`codex mcp add brainapi-local --url http://localhost:8001/mcp --bearer-token your-pat-here`
instead. The environment-variable form is safer, because the config file stays
shareable.

### Remote server

Point `url` at your deployment instead of `localhost`:

```toml
[mcp_servers.brainapi-local]
url = "https://brainapi.example.com/mcp"
bearer_token_env_var = "BRAINAPI_BEARER"
```

Use HTTPS for anything that is not on your own machine: the Bearer token is sent
on every request.

## Verify

**1. Codex sees the server.**

```bash
codex mcp list
```

Expected output (Codex CLI `v0.180.0`):

```text
Name            Url                        Bearer Token Env Var  Status   Auth
brainapi-local  http://localhost:8001/mcp  BRAINAPI_BEARER       enabled  Bearer token
```

`codex mcp list --json` shows the same entry with
`"transport": {"type": "streamable_http"}` and `"auth_status": "bearer_token"`.

**2. The tools are registered.**

Start Codex and ask it to list the tools of that server:

```bash
codex
```

```text
> Which tools does the MCP server brainapi-local expose?
```

Codex registers every tool the server returns under a namespaced tool group
called `mcp__brainapi_local`, so the answer names the four agent-first tools:
`brainapi_recall`, `brainapi_check`, `brainapi_remember` and
`brainapi_correct`. The full server tool list also includes the read/write
tools (`list_brains`, `list_facts`, `verify_fact`, `traverse_graph`,
`search_memory`, `search_semantically`, and the conflict/source-sync tools).

**3. Call a read-only tool.**

```text
> Use the brainapi_recall tool from brainapi-local to answer: what did I decide about pricing?
```

A working call returns the recalled facts. Tool errors come back as readable
text rather than crashing the turn, so a token or scope problem shows up as an
explanation inside the answer.

**From the shell, without the interactive UI:**

```bash
codex exec "Call brainapi_recall from brainapi-local with the question 'what did I decide about pricing?' and print the raw result"
```

## Common errors

**`brainapi_recall` returns `This token is not tied to a brain.`**
The MCP server is reachable and the tool ran, but the token is not bound to a
brain. Create a brain in the console and use that brain's BrainPAT, or pass
`brain_id` to the tool.

**Codex reports the server as unavailable, or `tools/list` never returns**
Check the server first: `curl http://localhost:8001/mcp/info` must return the
service JSON. Then check that `BRAINAPI_BEARER` is exported **in the same
shell** you start Codex from - Codex reads the variable at startup, and a token
set in a different terminal is invisible to it.

**`401` / `403` from `/mcp`**
The token is wrong, expired, or missing the needed scope. Write tools
(`verify_fact`, `reject_fact`) need the `verification` scope, which is not
granted by default; the read-only tools work with a normal BrainPAT.

**Tools do not appear after editing `config.toml`**
Restart Codex. MCP servers are connected at startup, and `~/.codex/config.toml`
is not re-read mid-session.

## More

- Other clients: see [the MCP recipes index](README.md).
- The MCP server itself: [`src/services/mcp/app.py`](../../src/services/mcp/app.py)
  for the routes and how the Bearer token is read.
- The stdio bridge, for clients that only speak stdio:
  [`mcp-stdio-http-bridge/README.md`](../../mcp-stdio-http-bridge/README.md).
