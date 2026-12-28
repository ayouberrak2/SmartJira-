"""TRL SFTTrainer orchestration for QLoRA fine-tuning on SmartJira delivery plans."""

import inspect
from pathlib import Path
from typing import Any

from src.data_processing.common.loader import load_yaml
from src.fine_tuning.model import load_base_and_peft_model


def load_sft_datasets(processed_dir: str | Path) -> tuple[Any, Any]:
    """Load preprocessed train and validation JSONL splits."""
    from datasets import load_dataset

    base = Path(processed_dir)
    train_ds = load_dataset("json", data_files=str(base / "train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=str(base / "validation.jsonl"), split="train")
    return train_ds, val_ds


def build_sft_config(train_cfg: dict[str, Any], max_steps: int | None = None) -> Any:
    """Create a TRL SFTConfig compatible with the installed TRL version."""
    import torch
    from trl import SFTConfig

    has_cuda = torch.cuda.is_available()
    kwargs: dict[str, Any] = {
        "output_dir": train_cfg["adapter_output_dir"],
        "num_train_epochs": train_cfg.get("num_train_epochs", 2),
        "per_device_train_batch_size": train_cfg.get("per_device_train_batch_size", 2),
        "per_device_eval_batch_size": train_cfg.get("per_device_eval_batch_size", 2),
        "gradient_accumulation_steps": train_cfg.get("gradient_accumulation_steps", 8),
        "learning_rate": train_cfg.get("learning_rate", 1e-4),
        "lr_scheduler_type": train_cfg.get("lr_scheduler_type", "cosine"),
        "warmup_ratio": train_cfg.get("warmup_ratio", 0.05),
        "weight_decay": train_cfg.get("weight_decay", 0.01),
        "logging_steps": train_cfg.get("logging_steps", 25),
        "eval_strategy": "steps",
        "eval_steps": train_cfg.get("eval_steps", 200),
        "save_strategy": "steps",
        "save_steps": train_cfg.get("save_steps", 200),
        "save_total_limit": train_cfg.get("save_total_limit", 3),
        "bf16": bool(train_cfg.get("bf16", True) and has_cuda),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True) and has_cuda),
        "seed": train_cfg.get("seed", 42),
        "report_to": "none",
    }
    if max_steps is not None and max_steps > 0:
        kwargs["max_steps"] = max_steps

    sig = inspect.signature(SFTConfig.__init__).parameters
    if "max_seq_length" in sig:
        kwargs["max_seq_length"] = train_cfg.get("max_seq_length", 4096)
    elif "max_length" in sig:
        kwargs["max_length"] = train_cfg.get("max_seq_length", 4096)

    if "completion_only_loss" in sig:
        kwargs["completion_only_loss"] = train_cfg.get("completion_only_loss", True)

    return SFTConfig(**kwargs)


def run_training(
    config_path: str | Path = "configs/sft.yaml",
    max_steps: int | None = None,
) -> Path:
    """Run QLoRA SFT training and save the resulting adapter and tokenizer."""
    from trl import SFTTrainer

    cfg = load_yaml(config_path)["sft"]
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]

    train_ds, val_ds = load_sft_datasets(cfg["output_dir"])
    model, tokenizer = load_base_and_peft_model(model_cfg, lora_cfg)
    sft_config = build_sft_config(train_cfg, max_steps=max_steps)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    output_dir = Path(train_cfg["adapter_output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return output_dir
