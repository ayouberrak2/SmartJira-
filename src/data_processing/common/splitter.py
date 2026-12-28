"""Dataset splitting utilities preserving existing domain-level splits."""

from collections import defaultdict
from typing import Any


def split_by_field(
    records: list[dict[str, Any]],
    split_field: str = "split",
    allowed_splits: tuple[str, ...] = ("train", "validation", "test"),
) -> dict[str, list[dict[str, Any]]]:
    """Group records by their split metadata field."""
    grouped: dict[str, list[dict[str, Any]]] = {s: [] for s in allowed_splits}
    for rec in records:
        split_name = rec.get(split_field)
        if split_name not in grouped:
            raise ValueError(f"Unexpected split '{split_name}'. Expected one of {allowed_splits}.")
        grouped[split_name].append(rec)
    return grouped


def check_domain_leakage(
    records: list[dict[str, Any]],
    domain_getter: Any,
    split_field: str = "split",
) -> dict[str, list[str]]:
    """Return any domains that appear in more than one split."""
    domain_splits: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        domain = domain_getter(rec)
        domain_splits[domain].add(rec.get(split_field, "unknown"))
    return {
        dom: sorted(splits)
        for dom, splits in domain_splits.items()
        if len(splits) > 1
    }
