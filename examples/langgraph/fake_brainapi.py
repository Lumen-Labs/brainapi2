"""Stand-in for the BrainAPI MCP server, so the tests need no running stack.

It knows one brain and one question. The recalled text is what BrainAPI 2.23.14
returned for the first sample fact, and errors have the same shape as BrainAPI's.
"""

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

BRAIN_ID = "testbrain"
QUESTION = "Who leads Project Heron?"
RECALLED = (
    "What's true for: Who leads Project Heron?\n"
    "- Project Heron LED_BY Priya Raman (unverified)\n"
    "  evidence: Project Heron is led by Priya Raman"
)
RECALL_ERROR = "Could not recall: storage is down"

server = FastMCP("fake-brainapi", log_level="WARNING")


def error(code: str, message: str) -> dict:
    """Build the result BrainAPI returns when a recall fails."""
    return {
        "text": message,
        "error": message,
        "code": code,
        "hint": None,
        "brain_id": "",
        "facts": [],
    }


@server.tool()
def brainapi_recall(question: str, as_of: str = "", brain_id: str = "") -> CallToolResult:
    """Recall what is true now or as of a date."""
    if brain_id != BRAIN_ID:
        reply = error("recall_failed", RECALL_ERROR)
    elif as_of == "not a date":
        reply = error("invalid_argument", "as_of is not a date")
    else:
        reply = {"text": RECALLED if question == QUESTION else "No matching facts."}
    return CallToolResult(
        content=[TextContent(type="text", text=reply["text"])], structuredContent=reply
    )


if __name__ == "__main__":
    server.run()
