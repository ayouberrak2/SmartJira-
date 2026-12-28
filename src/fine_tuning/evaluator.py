"""Evaluation of fine-tuned SmartJira LLM outputs on JSON validity and plan feasibility."""

import json
import re
from pathlib import Path
from typing import Any

from src.data_processing.common.loader import load_jsonl, load_yaml, save_json
from src.data_processing.sft.schemas import validate_sft_record

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_completion(raw_text: str) -> dict[str, Any] | None:
    """Strip optional markdown code fences and parse JSON completion."""
    cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def score_predictions(
    test_records: list[dict[str, Any]],
    predictions: list[str],
) -> dict[str, Any]:
    """Compute JSON validity, requirement coverage, DAG, capacity, and overall feasibility."""
    total = min(len(test_records), len(predictions))
    if total == 0:
        return {"total": 0}

    valid_json = 0
    feasible = 0
    dag_ok = 0
    cap_ok = 0
    cov_ok = 0
    sample_errors: list[dict[str, Any]] = []

    for i in range(total):
        rec = test_records[i]
        user_msg = rec["prompt"][-1]["content"]
        # Extract input JSON after the instruction line
        _, input_json_str = user_msg.split("\n", 1)
        input_obj = json.loads(input_json_str)

        parsed_output = parse_json_completion(predictions[i])
        if parsed_output is None:
            sample_errors.append({"index": i, "errors": ["Invalid JSON"]})
            continue
        valid_json += 1

        candidate = {
            "instruction": user_msg.split("\n", 1)[0],
            "input": input_obj,
            "output": parsed_output,
            "split": rec.get("split", "test"),
            "source": rec.get("source", "eval"),
        }

        if not validate_sft_record(candidate, True, True, True):
            feasible += 1
        else:
            errs = validate_sft_record(candidate, True, True, True)
            if len(sample_errors) < 10:
                sample_errors.append({"index": i, "errors": errs})

        if not validate_sft_record(candidate, True, False, False):
            dag_ok += 1
        if not validate_sft_record(candidate, False, True, False):
            cap_ok += 1
        if not validate_sft_record(candidate, False, False, True):
            cov_ok += 1

    return {
        "total_evaluated": total,
        "valid_json_rate": round(valid_json / total, 4),
        "feasible_plan_rate": round(feasible / total, 4),
        "dag_valid_rate": round(dag_ok / total, 4),
        "capacity_feasible_rate": round(cap_ok / total, 4),
        "requirement_coverage_rate": round(cov_ok / total, 4),
        "sample_errors": sample_errors,
    }


def run_evaluation(
    config_path: str | Path = "configs/sft.yaml",
    adapter_path: str | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Generate completions on the test split and score plan feasibility."""
    import torch
    from src.fine_tuning.model import load_base_and_peft_model

    cfg = load_yaml(config_path)["sft"]
    eval_cfg = cfg["evaluation"]
    test_records = load_jsonl(Path(cfg["output_dir"]) / "test.jsonl")

    limit = max_samples or eval_cfg.get("max_eval_samples", 100)
    test_records = test_records[:limit]

    adapter_dir = adapter_path or cfg["training"]["adapter_output_dir"]
    model, tokenizer = load_base_and_peft_model(cfg["model"], cfg["lora"], adapter_path=adapter_dir)
    model.eval()

    predictions: list[str] = []
    max_new_tokens = eval_cfg.get("max_new_tokens", 2560)

    for rec in test_records:
        text_prompt = tokenizer.apply_chat_template(
            rec["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(text_prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=eval_cfg.get("do_sample", False),
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        predictions.append(tokenizer.decode(gen_ids, skip_special_tokens=True))

    report = score_predictions(test_records, predictions)
    save_json(report, eval_cfg["report_path"])
    return report
