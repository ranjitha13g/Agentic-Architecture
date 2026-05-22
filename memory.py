"""
memory.py — Typed memory service backed by state/memory.json.

Four kinds of items: fact, preference, tool_outcome, scratchpad.
Reads are pure keyword search (no LLM).
Writes use an LLM classification call via Gateway V3 (remember) or
construct the item directly (record_outcome).

All LLM calls route through the gateway at http://localhost:8101.
No direct provider SDK imports.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

# Gateway client — resolved at import time via sys.path set in agent6.py
from client import LLM

from schemas import MemoryItem, ToolCall, _MemoryClassification

STATE_PATH = Path(__file__).parent / "state" / "memory.json"

# ---------------------------------------------------------------------------
# Stopwords for keyword scoring
# ---------------------------------------------------------------------------
_STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "of", "and",
    "or", "for", "with", "this", "that", "be", "are", "was", "were",
    "my", "me", "i", "you", "he", "she", "we", "they", "do", "did",
    "have", "has", "had", "from", "by", "as", "so", "up", "if", "its",
}

_llm = LLM()

# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _load() -> list[MemoryItem]:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not STATE_PATH.exists():
        return []
    try:
        raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return [MemoryItem.model_validate(item) for item in raw]
    except Exception:
        return []


def _save(items: list[MemoryItem]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(
        json.dumps([item.model_dump(mode="json") for item in items], indent=2),
        encoding="utf-8",
    )


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


# ---------------------------------------------------------------------------
# Read methods
# ---------------------------------------------------------------------------

def read(
    query: str,
    history: list[dict[str, Any]],
    kinds: list[str] | None = None,
    top_k: int = 8,
) -> list[MemoryItem]:
    """
    Keyword-overlap search.  No LLM cost.
    Builds a query token set from the query string + recent history descriptors.
    """
    items = _load()
    if kinds:
        items = [i for i in items if i.kind in kinds]
    if not items:
        return []

    # Augment query with recent action/answer descriptors from history
    recent_text = " ".join(
        str(e.get("result_descriptor", "") or e.get("text", ""))
        for e in history[-6:]
    )
    query_tokens = _tokenize(query + " " + recent_text)

    scored: list[tuple[float, MemoryItem]] = []
    for item in items:
        item_tokens = _tokenize(" ".join(item.keywords) + " " + item.descriptor)
        overlap = len(query_tokens & item_tokens)
        if overlap > 0:
            scored.append((overlap, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def filter_items(
    kinds: list[str] | None = None,
    goal_id: str | None = None,
    recent: int | None = None,
) -> list[MemoryItem]:
    """Structured filter — no LLM."""
    items = _load()
    if kinds:
        items = [i for i in items if i.kind in kinds]
    if goal_id:
        items = [i for i in items if i.goal_id == goal_id]
    if recent is not None:
        items = items[-recent:]
    return items


def relevant(
    query: str,
    kinds: list[str] | None = None,
    top_k: int = 5,
) -> list[MemoryItem]:
    """
    LLM-scored relevance over a kind-filtered candidate pool.
    Use only when keyword recall is too weak.
    """
    candidates = filter_items(kinds=kinds)
    if not candidates:
        return []

    candidate_text = "\n".join(
        f"[{i}] {c.kind}: {c.descriptor}"
        for i, c in enumerate(candidates)
    )
    prompt = (
        f"Query: {query}\n\n"
        f"Memory candidates:\n{candidate_text}\n\n"
        f"Return a JSON array of the {top_k} most relevant candidate indices "
        f"(integers), most relevant first.  Example: [2, 0, 4]"
    )
    try:
        resp = _llm.chat(
            prompt,
            auto_route="memory",
            response_format={"type": "json_object"},
            max_tokens=64,
            temperature=0,
        )
    except Exception:
        return candidates[:top_k]
    try:
        data = json.loads(resp.get("text", "[]"))
        if isinstance(data, list):
            indices = [int(x) for x in data if isinstance(x, int) and 0 <= x < len(candidates)]
            return [candidates[i] for i in indices[:top_k]]
    except Exception:
        pass
    return candidates[:top_k]


# ---------------------------------------------------------------------------
# Write methods
# ---------------------------------------------------------------------------

# JSON Schema for _MemoryClassification structured output
_CLASSIFICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["fact", "preference", "tool_outcome", "scratchpad"],
        },
        "keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "descriptor": {"type": "string"},
        "value": {"type": "object"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["kind", "keywords", "descriptor", "value", "confidence"],
    "additionalProperties": False,
}


def remember(
    raw_text: str,
    source: str,
    run_id: str,
    goal_id: str | None = None,
) -> MemoryItem:
    """
    Classify free-form text into a typed MemoryItem via one LLM call.
    Uses Gemini via provider="g" and response_format for structured output.
    No regex — parse response["parsed"] directly.
    """
    prompt = (
        "Classify the following text as a memory item for an AI agent.\n"
        "Extract the kind, keywords (3-8 tokens useful for future retrieval), "
        "a short human-readable descriptor (one line), a structured value dict, "
        "and a confidence score.\n\n"
        f"Text:\n{raw_text}"
    )
    try:
        resp = _llm.chat(
            prompt,
            provider="g",
            auto_route="memory",
            max_tokens=512,
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "schema": _CLASSIFICATION_SCHEMA,
                "name": "MemoryClassification",
                "strict": True,
            },
        )
    except Exception:
        resp = {}

    parsed = resp.get("parsed") or {}
    try:
        clf = _MemoryClassification.model_validate(parsed)
    except Exception:
        # Fallback: store as scratchpad so the run continues
        clf = _MemoryClassification(
            kind="scratchpad",
            keywords=list(_tokenize(raw_text))[:6],
            descriptor=raw_text[:120],
            value={"raw": raw_text},
            confidence=0.5,
        )

    item = MemoryItem(
        id=uuid.uuid4().hex[:12],
        kind=clf.kind,
        keywords=clf.keywords,
        descriptor=clf.descriptor,
        value=clf.value,
        artifact_id=None,
        source=source,
        run_id=run_id,
        goal_id=goal_id,
        confidence=clf.confidence,
    )

    items = _load()
    items.append(item)
    _save(items)
    return item


def record_outcome(
    tool_call: ToolCall,
    result_text: str,
    artifact_id: str | None,
    run_id: str,
    goal_id: str | None,
) -> MemoryItem:
    """
    Record an MCP dispatch result as a tool_outcome item.
    No LLM call — kind is tool_outcome by construction.
    """
    # Keywords: tool name tokens + first-argument value tokens
    kw_tokens = list(_tokenize(tool_call.name))
    for v in list(tool_call.arguments.values())[:2]:
        kw_tokens.extend(list(_tokenize(str(v)))[:4])
    keywords = list(dict.fromkeys(kw_tokens))[:10]  # deduplicate, cap

    first_arg = next(iter(tool_call.arguments.values()), "") if tool_call.arguments else ""
    descriptor = f"{tool_call.name}({str(first_arg)[:60]})"

    item = MemoryItem(
        id=uuid.uuid4().hex[:12],
        kind="tool_outcome",
        keywords=keywords,
        descriptor=descriptor,
        value={
            "tool": tool_call.name,
            "arguments": tool_call.arguments,
            "result_preview": result_text[:300],
        },
        artifact_id=artifact_id,
        source="action",
        run_id=run_id,
        goal_id=goal_id,
        confidence=1.0,
    )

    items = _load()
    items.append(item)
    _save(items)
    return item
