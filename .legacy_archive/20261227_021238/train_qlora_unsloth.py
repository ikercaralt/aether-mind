"""
AETHER-MIND RLVR — By Iker Caralt Amaro
Script: QLoRA 4-bit Surgical Fine-Tuning with Unsloth on Qwen2.5-Coder-7B-Instruct
Target Hardware: Single RTX 3090 / 4090 (24 GB VRAM) or RunPod / Vast.ai (~<$1/h)
Usage:
  python3 scripts/train_qlora_unsloth.py --dataset datasets/golden_pairs.jsonl --dry-run
  python3 scripts/train_qlora_unsloth.py --dataset datasets/golden_pairs.jsonl --epochs 2
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any


def build_training_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "model_name": args.model,
        "max_seq_length": args.max_seq_len,
        "load_in_4bit": True,
        "lora": {
            "r": 16,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "use_gradient_checkpointing": "unsloth",
        },
        "dataset": args.dataset,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": 4,
        "lr": 2e-4,
        "optimizer": "adamw_8bit",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AETHER-MIND QLoRA + Unsloth Trainer")
    parser.add_argument("--model", default="unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit")
    parser.add_argument("--dataset", default="datasets/golden_pairs.jsonl")
    parser.add_argument("--output-dir", default="models/aether_qwen25_coder_lora")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = build_training_config(args)
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return 0

    if not Path(args.dataset).exists():
        raise FileNotFoundError(f"Dataset curado no encontrado: {args.dataset}")

    import torch
    from datasets import load_dataset
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model_name"],
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        target_modules=cfg["lora"]["target_modules"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias="none",
        use_gradient_checkpointing=cfg["lora"]["use_gradient_checkpointing"],
        random_state=42,
    )

    raw_ds = load_dataset("json", data_files=cfg["dataset"], split="train")

    def format_chat(example: Dict[str, Any]) -> Dict[str, str]:
        text = tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}

    ds = raw_ds.map(format_chat)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=cfg["max_seq_length"],
        packing=True,
        args=TrainingArguments(
            output_dir=cfg["output_dir"],
            per_device_train_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["grad_accum"],
            warmup_steps=20,
            num_train_epochs=cfg["epochs"],
            learning_rate=cfg["lr"],
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            optim=cfg["optimizer"],
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            save_strategy="epoch",
        ),
    )

    trainer.train()
    model.save_pretrained(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"[OK] Adaptador QLoRA guardado en {cfg['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
