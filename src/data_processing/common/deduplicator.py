"""Deduplication utilities for structured JSON records."""

import hashlib
import json
from typing import Any, Callable


def canonical_hash(obj: Any) -> str:
    """Compute a deterministic SHA-256 hash of a JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def deduplicate_by_key(
    records: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], str],
) -> tuple[list[dict[str, Any]], int]:
    """Remove duplicate records by key while preserving order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    removed = 0
    for rec in records:
        key = key_fn(rec)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(rec)
    return unique, removed
