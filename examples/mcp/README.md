# MCP client recipes

One recipe per MCP client. Each one was written from a real, working setup and
says which client version it was tested against.

The BrainAPI MCP server runs on `http://localhost:8001/mcp` and speaks
Streamable HTTP. Start it with `make start-mcp` (or `brainapi start`).

| Client | Recipe |
| --- | --- |
| Codex CLI | [codex-cli.md](codex-cli.md) |

Clients that only support stdio can use the repository's
[stdio bridge](../../mcp-stdio-http-bridge/README.md) or an adapter, as the
Claude Desktop example in the [README](../../README.md#-connecting-claude-desktop-via-mcp)
does.
