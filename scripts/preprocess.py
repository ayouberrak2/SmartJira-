"""CLI entrypoint for running SmartJira data preprocessing pipelines."""

import argparse
import json
import sys
from pathlib import Path

# Ensure workspace root is on sys.path when invoked as `python scripts/preprocess.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing.sft.pipeline import run_sft_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SmartJira data preprocessing pipelines.")
    parser.add_argument(
        "--task",
        choices=["sft"],
        default="sft",
        help="Preprocessing pipeline to run (currently: sft).",
    )
    parser.add_argument(
        "--config",
        default="configs/sft.yaml",
        help="Path to the YAML config file.",
    )
    args = parser.parse_args()

    if args.task == "sft":
        result = run_sft_pipeline(args.config)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
