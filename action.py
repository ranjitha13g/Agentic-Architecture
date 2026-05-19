"""
action.py — Action role: pure MCP dispatch.

No LLM calls.  Receives a ToolCall, dispatches it to the live MCP
session, and returns (descriptor, artifact_id_or_None).

Two safety behaviours:
1. art: guard — any argument value that starts with "art:" is refused.
   Decision models occasionally hallucinate that artifact handles are
   valid file paths or URLs.  This blocks that dispatch and returns a
   clear error so the next Perception iteration can recover.
2. Artifact threshold — tool outputs larger than ARTIFACT_THRESHOLD bytes
   are stored in the artifact store.  Decision receives a short descriptor
   + preview instead of the full payload in its context window.
"""

from __future__ import annotations

from mcp import ClientSession

import artifacts as artifact_store_module
from schemas import ToolCall

ARTIFACT_THRESHOLD = 4_096  # bytes


def _collapse_content(result) -> str:
    """Flatten MCP CallToolResult content blocks to a single string."""
    if hasattr(result, "content"):
        parts = []
        for block in result.content:
            if hasattr(block, "text"):
                parts.append(block.text)
            elif hasattr(block, "content"):
                parts.append(str(block.content))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(result)


async def execute(
    session: ClientSession,
    tool_call: ToolCall,
) -> tuple[str, str | None]:
    """
    Dispatch tool_call via MCP.  Returns (descriptor, artifact_id_or_None).
    artifact_id is set only when the result exceeds ARTIFACT_THRESHOLD bytes.
    """
    # --- art: handle guard -----------------------------------------------
    for key, val in tool_call.arguments.items():
        if isinstance(val, str) and val.startswith("art:"):
            return (
                f"[ERROR] Argument '{key}' contains an artifact handle "
                f"'{val}'. Artifact handles are not valid tool arguments. "
                f"Raw bytes are provided via ATTACHED ARTIFACTS in the prompt.",
                None,
            )

    # --- MCP dispatch -------------------------------------------------------
    try:
        result = await session.call_tool(
            tool_call.name,
            arguments=tool_call.arguments,
        )
    except Exception as exc:
        return f"[ERROR] Tool dispatch failed: {exc}", None

    text = _collapse_content(result)
    blob = text.encode("utf-8", errors="replace")

    # --- Artifact threshold -------------------------------------------------
    if len(blob) > ARTIFACT_THRESHOLD:
        art_id = artifact_store_module.put(
            blob,
            content_type="text/plain",
            source=tool_call.name,
            descriptor=f"{tool_call.name}({next(iter(tool_call.arguments.values()), '')!s:.60})",
        )
        size_kb = len(blob) / 1024
        preview = text[:300].replace("\n", " ")
        descriptor = (
            f"[artifact {art_id}, {size_kb:.1f} KB] preview: {preview}"
        )
        return descriptor, art_id

    return text, None
