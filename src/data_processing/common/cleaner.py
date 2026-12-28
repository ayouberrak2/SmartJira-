"""Text and nested structure cleaning utilities."""

import re
from typing import Any

_WHITESPACE_RE = re.compile(r"[ \t]+")
_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(value: str) -> str:
    """Normalize whitespace and strip leading/trailing spaces in a string."""
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def clean_nested_strings(obj: Any) -> Any:
    """Recursively clean all string values inside dicts and lists."""
    if isinstance(obj, str):
        return clean_text(obj)
    if isinstance(obj, list):
        return [clean_nested_strings(item) for item in obj]
    if isinstance(obj, dict):
        return {k: clean_nested_strings(v) for k, v in obj.items()}
    return obj
