"""Token length analysis for formatted SFT chat records."""

import math
from typing import Any


def _load_hf_tokenizer(tokenizer_name: str | None) -> Any | None:
    if not tokenizer_name:
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(tokenizer_name)
    except Exception:
        return None


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _summarize(values: list[int], max_seq_length: int) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    s = sorted(values)
    n = len(s)
    over = sum(1 for v in s if v > max_seq_length)
    return {
        "count": n,
        "min": s[0],
        "mean": round(sum(s) / n, 2),
        "p50": _percentile(s, 0.50),
        "p95": _percentile(s, 0.95),
        "p99": _percentile(s, 0.99),
        "max": s[-1],
        "exceeding_max_seq_length": over,
        "exceeding_pct": round(100.0 * over / n, 3),
    }


def analyze_token_lengths(
    formatted_records: list[dict[str, Any]],
    max_seq_length: int = 4096,
    chars_per_token_estimate: float = 3.6,
    tokenizer_name: str | None = None,
) -> dict[str, Any]:
    """Compute prompt, completion, and total token length distributions."""
    tokenizer = _load_hf_tokenizer(tokenizer_name)
    method = f"hf:{tokenizer_name}" if tokenizer is not None else f"char_estimate({chars_per_token_estimate} chars/tok)"

    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    total_tokens: list[int] = []

    for rec in formatted_records:
        prompt_text = "\n".join(m["content"] for m in rec["prompt"])
        completion_text = "\n".join(m["content"] for m in rec["completion"])

        if tokenizer is not None:
            p_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))
            c_len = len(tokenizer.encode(completion_text, add_special_tokens=False))
        else:
            p_len = max(1, math.ceil(len(prompt_text) / chars_per_token_estimate))
            c_len = max(1, math.ceil(len(completion_text) / chars_per_token_estimate))

        prompt_tokens.append(p_len)
        completion_tokens.append(c_len)
        total_tokens.append(p_len + c_len)

    return {
        "method": method,
        "max_seq_length": max_seq_length,
        "prompt_tokens": _summarize(prompt_tokens, max_seq_length),
        "completion_tokens": _summarize(completion_tokens, max_seq_length),
        "total_tokens": _summarize(total_tokens, max_seq_length),
    }
