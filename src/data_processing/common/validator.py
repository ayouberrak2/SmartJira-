"""Generic record validation helpers."""

from typing import Any, Callable


def validate_records(
    records: list[dict[str, Any]],
    validator_fn: Callable[[dict[str, Any]], list[str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition records into valid and invalid lists with error reasons."""
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        errors = validator_fn(rec)
        if errors:
            invalid.append({"index": idx, "errors": errors})
        else:
            valid.append(rec)
    return valid, invalid
