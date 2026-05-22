"""
decision.py — Decision role: picks the next action for one goal.

Returns either a final answer (plain text) or a single MCP ToolCall.
Routes through Gateway V3 with auto_route="decision".
No regex on LLM output — uses tool_calls[] or text field directly.

Three prompt rules (from session notes):
1. Respond with exactly one output: answer OR one tool call.
2. "art:" prefixed strings are internal handles — never pass them to tools.
3. Substantive answers for extraction/synthesis/list/comparison goals.
"""

from __future__ import annotations

from typing import Any

from client import LLM
from schemas import DecisionOutput, Goal, MemoryItem, ToolCall

_llm = LLM()

DECISION_SYSTEM = """\
You are the Decision role in an agentic system.
You receive ONE goal and must respond with EXACTLY ONE of:
  A) A final answer in plain text
  B) A single tool call

RULES:
1. If the goal can be answered from MEMORY HITS or ATTACHED ARTIFACTS without
   calling a tool, answer directly.
2. When external work is needed, call EXACTLY ONE tool per response.
3. Strings beginning with "art:" are internal artifact handles.
   NEVER pass them as tool arguments (path, url, or any field).
   Raw bytes you need are already provided under ATTACHED ARTIFACTS if Perception
   decided you need them.
4. For goals that ask for extraction, summarization, synthesis, lists, comparisons,
   or decisions: your answer MUST be substantive — at least 3 full sentences or a
   numbered list with at least 3 items. Do NOT produce meta-answers like
   "I have fetched the page, how would you like to proceed?"
5. MEMORY HITS labelled "tool_outcome" are RECORDS of past completed actions —
   they are evidence of what was already done, NOT instructions to repeat the
   tool call. Read them for information; never call the same tool again just
   because a tool_outcome entry exists."""

# Gateway tier limits: HUGE (>8k tokens) is rejected with 503.
# 1 token ≈ 4 chars; leave ~2k tokens headroom for system prompt + goal + history.
# 12,000 chars ≈ 3,000 tokens → total prompt stays in the LARGE tier (→ Gemini).
_ATTACH_LIMIT = 12_000  # chars — keep Decision context window in LARGE tier


def _format_hits(hits: list[MemoryItem]) -> str:
    if not hits:
        return "(none)"
    return "\n".join(
        f"  [{i}] {h.kind}: {h.descriptor}"
        + (f" [has artifact: {h.artifact_id}]" if h.artifact_id else "")
        for i, h in enumerate(hits)
    )


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(empty)"
    lines = []
    for e in history[-5:]:
        it = e.get("iter", "?")
        if e.get("kind") == "answer":
            lines.append(f"  iter {it} ANSWER: {str(e.get('text', ''))[:200]}")
        elif e.get("kind") == "action":
            lines.append(
                f"  iter {it} ACTION: {e.get('tool', '')} "
                f"→ {str(e.get('result_descriptor', ''))[:150]}"
            )
    return "\n".join(lines) or "(empty)"


def _format_attached(attached: list[tuple[str, bytes]]) -> str:
    if not attached:
        return ""
    parts = []
    for art_id, blob in attached:
        try:
            text = blob.decode("utf-8", errors="replace")
        except Exception:
            text = repr(blob[:200])
        truncated = text[:_ATTACH_LIMIT]
        if len(text) > _ATTACH_LIMIT:
            truncated += f"\n... [truncated, {len(text)} chars total]"
        parts.append(f"--- {art_id} ---\n{truncated}")
    return "\n\n".join(parts)


def next_step(
    goal: Goal,
    hits: list[MemoryItem],
    attached: list[tuple[str, bytes]],
    history: list[dict],
    mcp_tools: list[dict[str, Any]],
) -> DecisionOutput:
    """
    One LLM call via Gateway V3.  Returns DecisionOutput with either
    an answer string or a single ToolCall.
    """
    hits_block = _format_hits(hits)
    history_block = _format_history(history)

    user_parts = [
        f"GOAL:\n{goal.text}",
        f"\nMEMORY HITS:\n{hits_block}",
        f"\nRECENT HISTORY:\n{history_block}",
    ]

    attached_block = _format_attached(attached)
    if attached_block:
        user_parts.append(f"\nATTACHED ARTIFACTS:\n{attached_block}")

    user_msg = "\n".join(user_parts)

    try:
        resp = _llm.chat(
            messages=[{"role": "user", "content": user_msg}],
            system=DECISION_SYSTEM,
            tools=mcp_tools,
            tool_choice="auto",
            auto_route="decision",
            max_tokens=2048,
            temperature=0.7,
        )
    except Exception as exc:
        # Gateway unavailable or context too large — return an error answer so
        # the agent loop can continue rather than crashing the whole run.
        return DecisionOutput(answer=f"[DECISION ERROR: {exc}]")

    tool_calls = resp.get("tool_calls", [])
    if tool_calls:
        tc = tool_calls[0]
        return DecisionOutput(
            tool_call=ToolCall(
                name=tc["name"],
                arguments=tc.get("arguments", {}),
            )
        )

    answer = resp.get("text", "").strip()
    if not answer:
        answer = "(no answer produced)"
    return DecisionOutput(answer=answer)
