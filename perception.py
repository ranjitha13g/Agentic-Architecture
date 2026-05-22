"""
perception.py — Perception role: orchestrator and goal tracker.

Pinned to Gemini (provider="g"), temperature=1.0 to avoid looping.
Uses structured output (response_format) — no regex on LLM output.

Security properties:
- Goals are identified by position, not by LLM-generated id strings.
- Artifact attachment uses integer indices into the hits list, not raw
  "art:..." handle strings, so the model cannot hallucinate a handle.
- Sticky-done guard: once done=True, a goal can never go back to False.
"""

from __future__ import annotations

import sys
from typing import Any

# Gateway client resolved via sys.path set in agent6.py
from client import LLM

from schemas import Goal, MemoryItem, Observation

_llm = LLM()

# ---------------------------------------------------------------------------
# JSON Schema for Perception's structured output
# The LLM outputs goals WITHOUT ids and uses an integer artifact_index
# (not the raw art:... string) to reference attachments.
# ---------------------------------------------------------------------------
PERCEPTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "goals": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "done": {"type": "boolean"},
                    "attach_artifact_index": {
                        "anyOf": [{"type": "integer"}, {"type": "null"}],
                        "description": (
                            "0-based index into the artifact_index list "
                            "(only hits tagged [artifact_index=N] are valid). "
                            "null if no attachment needed."
                        ),
                    },
                },
                "required": ["text", "done"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["goals"],
    "additionalProperties": False,
}

PERCEPTION_SYSTEM = """\
You are the Perception role in an agentic system.
You receive a user query, memory hits, run history, and optionally a prior goal list.
You output a JSON object with a single "goals" array.

RULES:
1. If PRIOR GOALS section is absent or empty: decompose the query into 1-4 clear,
   bounded goals. Each goal is a short imperative statement.
2. If PRIOR GOALS is provided: output EXACTLY the same number of goals in the same
   order. Update done=true for any goal whose result appears in HISTORY.
   Once done=true it stays done=true — never flip it back.
3. For the FIRST unfinished goal: if answering it requires reading raw bytes from a
   previously fetched artifact, set attach_artifact_index to the [artifact_index=N]
   value of the relevant hit. Leave it null otherwise.
4. DO NOT add, remove, or reorder goals once the list is established.
5. SYNTHESIS SAFETY: if the first unfinished goal contains words like
   "synthesise", "extract", "list", "compare", "decide", "analyse", "summarize"
   AND any memory hit has [artifact_index=N], set attach_artifact_index to
   the most recent relevant artifact's index."""


def _format_hits(hits: list[MemoryItem]) -> tuple[str, list[str]]:
    """
    Returns a formatted hit block and the artifact_index list
    (parallel list of artifact_ids for hits that carry one).
    """
    lines: list[str] = []
    artifact_index: list[str] = []  # artifact_ids in encounter order

    for i, hit in enumerate(hits):
        line = f"[hit {i}] {hit.kind}: {hit.descriptor}"
        if hit.artifact_id:
            idx = len(artifact_index)
            line += f" [artifact_index={idx}]"
            artifact_index.append(hit.artifact_id)
        lines.append(line)

    block = "\n".join(lines) if lines else "(none)"
    return block, artifact_index


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(empty)"
    lines = []
    for e in history[-8:]:
        it = e.get("iter", "?")
        kind = e.get("kind", "?")
        if kind == "answer":
            lines.append(f"  iter {it} ANSWER [{e.get('goal_id','')}]: {str(e.get('text',''))[:200]}")
        elif kind == "action":
            lines.append(
                f"  iter {it} ACTION [{e.get('goal_id','')}]: "
                f"{e.get('tool','')}({str(e.get('arguments',''))[:80]}) "
                f"→ {str(e.get('result_descriptor',''))[:120]}"
            )
    return "\n".join(lines) or "(empty)"


def _format_prior_goals(prior_goals: list[Goal]) -> str:
    if not prior_goals:
        return "(none — first iteration, decompose the query into goals)"
    lines = []
    for i, g in enumerate(prior_goals):
        status = "done" if g.done else "open"
        lines.append(f"  [{i}] [{status}] {g.text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def observe(
    query: str,
    hits: list[MemoryItem],
    history: list[dict],
    prior_goals: list[Goal],
    run_id: str,
) -> Observation:
    """
    One LLM call (Gemini, temperature=1.0, structured output).
    Returns an Observation with the current goal list.
    """
    hits_block, artifact_index = _format_hits(hits)
    history_block = _format_history(history)
    prior_block = _format_prior_goals(prior_goals)

    user_msg = (
        f"ORIGINAL QUERY:\n{query}\n\n"
        f"PRIOR GOALS:\n{prior_block}\n\n"
        f"MEMORY HITS:\n{hits_block}\n\n"
        f"HISTORY:\n{history_block}"
    )

    try:
        resp = _llm.chat(
            messages=[{"role": "user", "content": user_msg}],
            system=PERCEPTION_SYSTEM,
            provider="g",
            temperature=1.0,
            max_tokens=1024,
            response_format={
                "type": "json_schema",
                "schema": PERCEPTION_SCHEMA,
                "name": "Observation",
                "strict": True,
            },
        )
    except Exception:
        # Gateway unavailable (502/503/rate-limit) — keep prior goals unchanged
        # so the agent loop can continue without crashing.
        if prior_goals:
            return Observation(goals=prior_goals)
        return Observation(goals=[Goal(text=query, done=False)])

    parsed = resp.get("parsed") or {}
    raw_goals: list[dict] = parsed.get("goals", [])

    # Safety: if LLM returned empty goals, keep prior or create a single fallback
    if not raw_goals:
        if prior_goals:
            return Observation(goals=prior_goals)
        raw_goals = [{"text": query, "done": False, "attach_artifact_index": None}]

    goals: list[Goal] = []
    for i, rg in enumerate(raw_goals):
        # Assign stable ids by position
        if prior_goals and i < len(prior_goals):
            goal_id = prior_goals[i].id
            # Sticky-done: prior was done → stays done regardless of LLM
            done = prior_goals[i].done or bool(rg.get("done", False))
        else:
            goal_id = f"goal_{i}"
            done = bool(rg.get("done", False))

        # Resolve artifact index → actual art: handle
        attach_id: str | None = None
        idx = rg.get("attach_artifact_index")
        if idx is not None and isinstance(idx, int) and 0 <= idx < len(artifact_index):
            attach_id = artifact_index[idx]

        goals.append(Goal(
            id=goal_id,
            text=rg.get("text", f"goal_{i}"),
            done=done,
            attach_artifact_id=attach_id,
        ))

    # If prior had MORE goals than LLM returned, preserve the extras (sticky)
    if prior_goals and len(prior_goals) > len(goals):
        for extra in prior_goals[len(goals):]:
            goals.append(extra)

    return Observation(goals=goals)
