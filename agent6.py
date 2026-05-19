"""
agent6.py — Main orchestrator: wires Memory, Perception, Decision, Action
            into the iterative loop described in Session 6.

Usage:
    uv run python agent6.py "your query here"

The gateway (llm_gatewayv3/llm_gatewayV3) must be running on port 8101.
Start it with:  cd llm_gatewayv3/llm_gatewayV3 && ./run.sh
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Gateway client path — must come before any local module imports that
# import from `client`.
# ---------------------------------------------------------------------------
_GW_PATH = Path(__file__).parent / "llm_gatewayv3" / "llm_gatewayV3"
# Append (not insert) so our local schemas.py takes priority over the gateway's.
# client.py has no local imports so it resolves fine from the appended path.
if str(_GW_PATH) not in sys.path:
    sys.path.append(str(_GW_PATH))

# ---------------------------------------------------------------------------
# Local role modules
# ---------------------------------------------------------------------------
import action
import artifacts as artifact_store
import decision
import memory
import perception
from schemas import Goal, Observation

# ---------------------------------------------------------------------------
# MCP
# ---------------------------------------------------------------------------
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MAX_ITERATIONS = 20
GATEWAY_URL = "http://localhost:8101"
MCP_SERVER = Path(__file__).parent / "mcp_server.py"


# ---------------------------------------------------------------------------
# Gateway health check
# ---------------------------------------------------------------------------

def ensure_gateway() -> None:
    try:
        r = httpx.get(f"{GATEWAY_URL}/v1/routers", timeout=5)
        r.raise_for_status()
    except Exception as exc:
        raise RuntimeError(
            f"LLM Gateway V3 is not running on port 8101.\n"
            f"Start it with:  cd llm_gatewayv3/llm_gatewayV3 && ./run.sh\n"
            f"Error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# MCP session context manager
# ---------------------------------------------------------------------------

@asynccontextmanager
async def mcp_session():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER)],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


# ---------------------------------------------------------------------------
# Tool format helpers
# ---------------------------------------------------------------------------

def mcp_tools_for_decision(mcp_tools) -> list[dict[str, Any]]:
    """Convert MCP Tool objects to gateway ToolDef dicts."""
    result = []
    for t in mcp_tools:
        schema = {}
        if hasattr(t, "inputSchema") and t.inputSchema:
            raw = t.inputSchema
            schema = dict(raw) if not isinstance(raw, dict) else raw
        result.append({
            "name": t.name,
            "description": t.description or "",
            "input_schema": schema,
        })
    return result


# ---------------------------------------------------------------------------
# Final answer assembly
# ---------------------------------------------------------------------------

def final_answer_from(history: list[dict]) -> str:
    answers = [
        (e.get("goal_id", ""), e.get("text", ""))
        for e in history
        if e.get("kind") == "answer" and e.get("text")
    ]
    if not answers:
        # Fallback: return the last action result descriptor
        for e in reversed(history):
            if e.get("result_descriptor"):
                return f"[Completed]\n{e['result_descriptor']}"
        return "No answer produced."

    if len(answers) == 1:
        return answers[0][1]

    parts = []
    for goal_id, text in answers:
        parts.append(f"[{goal_id}]\n{text}")
    return "\n\n---\n\n".join(parts)


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def _print_iter(it: int, obs: Observation) -> None:
    print(f"\n─── iter {it} ───")
    print("[perception]")
    for g in obs.goals:
        status = "done" if g.done else "open"
        attach = f"  attach={g.attach_artifact_id}" if g.attach_artifact_id else ""
        print(f"  [{status}] {g.text}{attach}")


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------

async def run(query: str) -> str:
    ensure_gateway()

    run_id = uuid.uuid4().hex[:8]
    history: list[dict] = []
    prior_goals: list[Goal] = []

    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"Run ID: {run_id}")
    print(f"{'='*60}")

    # Durable memory: classify the query so facts/preferences in it
    # survive into future runs.
    print("[memory.remember] classifying query...")
    mem_item = memory.remember(query, source="user_query", run_id=run_id)
    print(f"  → {mem_item.kind}: {mem_item.descriptor}")

    async with mcp_session() as session:
        raw_tools = (await session.list_tools()).tools
        tools = mcp_tools_for_decision(raw_tools)
        print(f"[mcp] {len(tools)} tools loaded: {[t['name'] for t in tools]}")

        for it in range(1, MAX_ITERATIONS + 1):

            # 1. Memory read
            hits = memory.read(query, history)
            print(f"\n[memory.read]  {len(hits)} hits")
            for h in hits:
                art = f" [artifact: {h.artifact_id}]" if h.artifact_id else ""
                print(f"  {h.kind}: {h.descriptor}{art}")

            # 2. Perception
            obs = perception.observe(query, hits, history, prior_goals, run_id)
            prior_goals = obs.goals
            _print_iter(it, obs)

            if obs.all_done:
                print("\n[done] all goals satisfied")
                break

            goal = obs.next_unfinished()
            if goal is None:
                break

            # 3. Artifact attachment
            attached: list[tuple[str, bytes]] = []
            if goal.attach_artifact_id and artifact_store.exists(goal.attach_artifact_id):
                blob = artifact_store.get_bytes(goal.attach_artifact_id)
                attached.append((goal.attach_artifact_id, blob))
                print(f"[attach]  {goal.attach_artifact_id} ({len(blob):,} bytes)")

            # 4. Decision
            out = decision.next_step(goal, hits, attached, history, tools)

            if out.is_answer:
                print(f"[decision]  ANSWER: {out.answer[:160]}{'...' if len(out.answer) > 160 else ''}")
                history.append({
                    "iter": it,
                    "kind": "answer",
                    "goal_id": goal.id,
                    "text": out.answer,
                })
                continue

            # 5. Action
            tc = out.tool_call
            print(f"[decision]  TOOL_CALL: {tc.name}({tc.arguments})")
            result_text, art_id = await action.execute(session, tc)
            print(f"[action]    → {result_text[:160]}{'...' if len(result_text) > 160 else ''}")

            # 6. Record outcome in memory (before appending to history
            #    so next memory.read() can find it)
            memory.record_outcome(
                tool_call=tc,
                result_text=result_text,
                artifact_id=art_id,
                run_id=run_id,
                goal_id=goal.id,
            )

            history.append({
                "iter": it,
                "kind": "action",
                "goal_id": goal.id,
                "tool": tc.name,
                "arguments": tc.arguments,
                "result_descriptor": result_text[:300],
                "artifact_id": art_id,
            })

        else:
            print(f"\n[warn] reached MAX_ITERATIONS ({MAX_ITERATIONS})")

    answer = final_answer_from(history)
    print(f"\n{'='*60}")
    print("FINAL ANSWER:")
    print(answer)
    print(f"{'='*60}\n")
    return answer


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python agent6.py \"your query here\"")
        sys.exit(1)
    query = sys.argv[1]
    asyncio.run(run(query))
