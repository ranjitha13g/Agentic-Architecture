"""
artifacts.py — Content-addressable file store for large tool outputs.

Raw bytes produced by MCP tools live here.  Memory holds only the
"art:<sha256-prefix>" handle.  Decision sees the bytes only when
Perception explicitly attaches them to a goal.

Storage layout under state/artifacts/:
    <sha256-prefix>.bin   — raw bytes
    <sha256-prefix>.json  — Artifact metadata
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from schemas import Artifact

ARTIFACT_DIR = Path(__file__).parent / "state" / "artifacts"


def _ensure_dir() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def _key(artifact_id: str) -> str:
    """Strip the 'art:' prefix to get the bare filename stem."""
    return artifact_id.removeprefix("art:")


def put(
    blob: bytes,
    *,
    content_type: str,
    source: str,
    descriptor: str,
) -> str:
    """
    Store blob and return its artifact_id ("art:<sha256-prefix>").
    Idempotent: identical bytes always map to the same id.
    """
    _ensure_dir()
    digest = hashlib.sha256(blob).hexdigest()[:16]
    artifact_id = f"art:{digest}"
    stem = _key(artifact_id)

    bin_path = ARTIFACT_DIR / f"{stem}.bin"
    meta_path = ARTIFACT_DIR / f"{stem}.json"

    if not bin_path.exists():
        bin_path.write_bytes(blob)

    if not meta_path.exists():
        meta = Artifact(
            id=artifact_id,
            content_type=content_type,
            size_bytes=len(blob),
            source=source,
            descriptor=descriptor,
        )
        meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    return artifact_id


def get_bytes(artifact_id: str) -> bytes:
    stem = _key(artifact_id)
    return (ARTIFACT_DIR / f"{stem}.bin").read_bytes()


def get_meta(artifact_id: str) -> Artifact:
    stem = _key(artifact_id)
    raw = (ARTIFACT_DIR / f"{stem}.json").read_text(encoding="utf-8")
    return Artifact.model_validate_json(raw)


def exists(artifact_id: str) -> bool:
    stem = _key(artifact_id)
    return (ARTIFACT_DIR / f"{stem}.bin").exists()
