"""CLI entrypoint for SmartJira QLoRA fine-tuning and evaluation."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing.common.loader import load_jsonl, load_yaml
from src.fine_tuning.evaluator import run_evaluation, score_predictions
from src.fine_tuning.trainer import load_sft_datasets, run_training


def run_dry_check(config_path: str) -> dict[str, object]:
    """Validate config, dataset splits, and evaluator scoring without loading GPU weights."""
    cfg = load_yaml(config_path)["sft"]
    train_ds, val_ds = load_sft_datasets(cfg["output_dir"])
    test_records = load_jsonl(Path(cfg["output_dir"]) / "test.jsonl")[:20]
    # Sanity-check evaluator against ground-truth completions
    gt_completions = [r["completion"][0]["content"] for r in test_records]
    eval_sanity = score_predictions(test_records, gt_completions)

    return {
        "status": "dry_run_ok",
        "base_model": cfg["model"]["base_model_name"],
        "adapter_output_dir": cfg["training"]["adapter_output_dir"],
        "train_examples": len(train_ds),
        "validation_examples": len(val_ds),
        "evaluator_ground_truth_sanity": eval_sanity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune and evaluate SmartJira LLM (QLoRA / TRL).")
    parser.add_argument("--config", default="configs/sft.yaml", help="Path to SFT YAML config.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate adapter on test split.")
    parser.add_argument("--adapter-path", default=None, help="Optional adapter path for evaluation.")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Limit test samples for evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="Verify config, datasets, and evaluator without GPU.")
    args = parser.parse_args()

    if args.dry_run:
        result = run_dry_check(args.config)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    if not args.eval_only:
        adapter_dir = run_training(args.config, max_steps=args.max_steps)
        print(f"Adapter saved to: {adapter_dir}")

    report = run_evaluation(
        args.config,
        adapter_path=args.adapter_path,
        max_samples=args.max_eval_samples,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
