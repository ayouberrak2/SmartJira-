"""Chat prompt/completion formatter for Qwen / TRL supervised fine-tuning."""

import json
from typing import Any


def format_sft_record(
    rec: dict[str, Any],
    system_prompt: str,
    ensure_ascii: bool = False,
) -> dict[str, Any]:
    """Format a validated SFT project record into TRL chat prompt/completion format."""
    user_payload = json.dumps(rec["input"], ensure_ascii=ensure_ascii)
    assistant_payload = json.dumps(rec["output"], ensure_ascii=ensure_ascii)

    return {
        "project_id": rec["input"]["project_id"],
        "domain": rec["input"]["project_name"],
        "split": rec["split"],
        "source": rec["source"],
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"{rec['instruction']}\n{user_payload}"},
        ],
        "completion": [
            {"role": "assistant", "content": assistant_payload},
        ],
    }
