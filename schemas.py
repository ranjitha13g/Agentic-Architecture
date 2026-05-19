"""
schemas.py — Pydantic v2 contracts for all role boundaries in agent6.

Every input and output crossing a role boundary is an instance of one of
these models.  No free-form dicts between roles; no regex on LLM output.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class MemoryItem(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    keywords: list[str]
    descriptor: str          # one short human-readable line
    value: dict[str, Any]    # structured payload
    artifact_id: str | None = None   # "art:<sha256-prefix>" handle
    source: str
    run_id: str
    goal_id: str | None = None
    confidence: float = 1.0
    created_at: datetime = Field(default_factory=datetime.utcnow)


class _MemoryClassification(BaseModel):
    """Internal model: structured output from the LLM memory-classifier call."""
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    keywords: list[str]
    descriptor: str
    value: dict[str, Any]
    confidence: float = 1.0


# ---------------------------------------------------------------------------
# Artifact store
# ---------------------------------------------------------------------------

class Artifact(BaseModel):
    id: str          # "art:<sha256-prefix>"
    content_type: str
    size_bytes: int
    source: str
    descriptor: str


# ---------------------------------------------------------------------------
# Perception / Observation
# ---------------------------------------------------------------------------

class Goal(BaseModel):
    id: str
    text: str                        # short imperative description
    done: bool = False
    attach_artifact_id: str | None = None

    def __repr__(self) -> str:       # pretty-print in logs
        status = "done" if self.done else "open"
        attach = f"  attach={self.attach_artifact_id}" if self.attach_artifact_id else ""
        return f"[{status}] {self.text}{attach}"


class Observation(BaseModel):
    goals: list[Goal]

    @property
    def all_done(self) -> bool:
        return bool(self.goals) and all(g.done for g in self.goals)

    def next_unfinished(self) -> Goal | None:
        for g in self.goals:
            if not g.done:
                return g
        return None


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class DecisionOutput(BaseModel):
    answer: str | None = None          # exactly one of these two is populated
    tool_call: ToolCall | None = None

    @model_validator(mode="after")
    def _one_of(self) -> "DecisionOutput":
        if self.answer is None and self.tool_call is None:
            raise ValueError("DecisionOutput must have either answer or tool_call")
        if self.answer is not None and self.tool_call is not None:
            raise ValueError("DecisionOutput must have exactly one of answer or tool_call")
        return self

    @property
    def is_answer(self) -> bool:
        return self.answer is not None
