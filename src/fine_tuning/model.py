"""Model, quantization, tokenizer, and LoRA setup for SmartJira LLM fine-tuning."""

from typing import Any


def _resolve_torch_dtype(dtype_name: str) -> Any:
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name, torch.bfloat16)


def load_tokenizer(model_cfg: dict[str, Any]) -> Any:
    """Load and configure the Hugging Face tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model_name"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_lora_config(lora_cfg: dict[str, Any]) -> Any:
    """Build a PEFT LoraConfig from YAML configuration."""
    from peft import LoraConfig

    return LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )


def load_base_and_peft_model(
    model_cfg: dict[str, Any],
    lora_cfg: dict[str, Any],
    adapter_path: str | None = None,
) -> tuple[Any, Any]:
    """Load base causal LM (with 4-bit QLoRA on CUDA) and attach or load LoRA adapter."""
    import torch
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    has_cuda = torch.cuda.is_available()
    use_4bit = bool(model_cfg.get("use_4bit", True) and has_cuda)

    quant_config = None
    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=_resolve_torch_dtype(
                model_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
            ),
            bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_name"],
        quantization_config=quant_config,
        device_map="auto" if has_cuda else None,
        torch_dtype=_resolve_torch_dtype(model_cfg.get("bnb_4bit_compute_dtype", "bfloat16"))
        if has_cuda
        else torch.float32,
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )

    tokenizer = load_tokenizer(model_cfg)

    if adapter_path:
        peft_model = PeftModel.from_pretrained(model, adapter_path)
        return peft_model, tokenizer

    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    peft_config = build_lora_config(lora_cfg)
    peft_model = get_peft_model(model, peft_config)
    return peft_model, tokenizer
