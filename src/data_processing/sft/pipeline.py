"""End-to-end SFT data preprocessing pipeline."""

from collections import Counter
from pathlib import Path
from typing import Any

from src.data_processing.common.cleaner import clean_nested_strings
from src.data_processing.common.deduplicator import canonical_hash, deduplicate_by_key
from src.data_processing.common.loader import load_jsonl, load_yaml, save_json, save_jsonl
from src.data_processing.common.splitter import check_domain_leakage, split_by_field
from src.data_processing.common.validator import validate_records
from src.data_processing.sft.formatter import format_sft_record
from src.data_processing.sft.schemas import validate_sft_record
from src.data_processing.sft.token_analyzer import analyze_token_lengths


def run_sft_pipeline(config_path: str | Path = "configs/sft.yaml") -> dict[str, Any]:
    """Execute the full SFT preprocessing pipeline and return summary reports."""
    cfg = load_yaml(config_path)["sft"]
    input_file = cfg["input_file"]
    interim_file = cfg["interim_file"]
    output_dir = Path(cfg["output_dir"])
    reports_dir = Path(cfg["reports_dir"])

    raw_records = load_jsonl(input_file)
    cleaned_records = [clean_nested_strings(r) for r in raw_records]

    dedup_key = cfg["deduplication"]["key"]
    unique_records, removed_dups = deduplicate_by_key(
        cleaned_records,
        key_fn=lambda r: r["input"][dedup_key],
    )

    input_hash_dups = 0
    if cfg["deduplication"].get("check_input_hash", True):
        seen_hashes: set[str] = set()
        for r in unique_records:
            h = canonical_hash(r["input"])
            if h in seen_hashes:
                input_hash_dups += 1
            seen_hashes.add(h)

    val_cfg = cfg["validation"]
    valid_records, invalid_records = validate_records(
        unique_records,
        validator_fn=lambda r: validate_sft_record(
            r,
            require_valid_dag=val_cfg.get("require_valid_dag", True),
            require_capacity_feasible=val_cfg.get("require_capacity_feasible", True),
            require_requirement_coverage=val_cfg.get("require_requirement_coverage", True),
        ),
    )

    records_to_use = valid_records if val_cfg.get("drop_invalid", True) else unique_records
    save_jsonl(records_to_use, interim_file, ensure_ascii=cfg["formatting"].get("ensure_ascii", False))

    leakage = check_domain_leakage(records_to_use, domain_getter=lambda r: r["input"]["project_name"])
    splits = split_by_field(records_to_use, split_field="split")

    system_prompt = cfg["formatting"]["system_prompt"]
    ensure_ascii = cfg["formatting"].get("ensure_ascii", False)

    formatted_all: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    for split_name, split_records in splits.items():
        formatted_split = [
            format_sft_record(r, system_prompt=system_prompt, ensure_ascii=ensure_ascii)
            for r in split_records
        ]
        save_jsonl(formatted_split, output_dir / f"{split_name}.jsonl", ensure_ascii=ensure_ascii)
        split_counts[split_name] = len(formatted_split)
        formatted_all.extend(formatted_split)

    tok_cfg = cfg["token_analysis"]
    token_stats = analyze_token_lengths(
        formatted_all,
        max_seq_length=tok_cfg.get("max_seq_length", 4096),
        chars_per_token_estimate=tok_cfg.get("chars_per_token_estimate", 3.6),
        tokenizer_name=tok_cfg.get("tokenizer_name"),
    )

    quality_report = {
        "sft": {
            "raw_records": len(raw_records),
            "duplicates_removed_by_key": removed_dups,
            "duplicate_input_hashes": input_hash_dups,
            "valid_records": len(valid_records),
            "invalid_records": len(invalid_records),
            "invalid_samples": invalid_records[:10],
            "domain_leakage": leakage,
        }
    }

    role_counts = Counter(t["role"] for r in records_to_use for t in r["output"]["tasks"])
    complexity_counts = Counter(t["complexity"] for r in records_to_use for t in r["output"]["tasks"])
    source_counts = Counter(r["source"] for r in records_to_use)

    stats_report = {
        "sft": {
            "total_projects": len(records_to_use),
            "total_tasks": sum(role_counts.values()),
            "splits": split_counts,
            "sources": dict(source_counts),
            "roles": dict(role_counts),
            "complexity": dict(complexity_counts),
            "token_analysis": token_stats,
        }
    }

    save_json(quality_report, reports_dir / "data_quality.json")
    save_json(stats_report, reports_dir / "statistics.json")

    return {"quality": quality_report, "statistics": stats_report}
