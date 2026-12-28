"""Portable GRPO Trainer: Qwen2.5-Coder + PEFT LoRA + TRL GRPOTrainer (AMD ROCm / Intel XPU / CUDA / CPU)."""

from __future__ import annotations
import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from aether_mind.hardware_doctor import run_hardware_doctor
from aether_mind.sandbox_judge import SandboxJudge


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--dataset", default="datasets/rlvr_prompts.jsonl")
    ap.add_argument("--output-dir", default="models/aether_qwen_grpo_lora")
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hw = run_hardware_doctor()
    judge = SandboxJudge()
    rows = [json.loads(ln) for ln in Path(args.dataset).read_text(encoding="utf-8").splitlines() if ln.strip()]

    if args.dry_run:
        print(json.dumps({
            "model": args.model, "trainer": "peft.LoraConfig + trl.GRPOTrainer (adamw_torch)",
            "vendor": hw.vendor, "torch_backend": hw.torch_backend, "ram_gb": hw.ram_gb,
            "docker_ready": judge.docker_ready, "dataset_samples": len(rows),
        }, indent=2))
        return 0

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    def reward_fn(prompts: List[Any], completions: List[Any], **kw: Any) -> List[float]:
        langs = kw.get("language", ["cpp"] * len(completions))
        harnesses = kw.get("test_harness", [""] * len(completions))
        out: List[float] = []
        for c, l, h in zip(completions, langs, harnesses):
            txt = c[-1]["content"] if isinstance(c, list) and c and isinstance(c[-1], dict) else str(c)
            out.append(float(judge.judge(txt, str(l), str(h)).reward))
        return out

    dtype = torch.bfloat16 if hw.torch_backend in ("amd-rocm", "intel-xpu", "nvidia-cuda") and getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto" if hw.torch_backend != "cpu" else None, low_cpu_mem_usage=True)
    model.gradient_checkpointing_enable()
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": r["prompt"]}], "language": r["language"], "test_harness": r["test_harness"]} for r in rows])
    cfg = GRPOConfig(
        output_dir=args.output_dir, learning_rate=5e-6, per_device_train_batch_size=1,
        gradient_accumulation_steps=4, num_generations=args.num_generations,
        max_prompt_length=512, max_completion_length=512, max_steps=args.max_steps,
        logging_steps=1, save_steps=25, optim="adamw_torch", report_to="none",
        bf16=(dtype == torch.bfloat16), max_grad_norm=0.5,
    )
    tok_kw = "processing_class" if "processing_class" in inspect.signature(GRPOTrainer.__init__).parameters else "tokenizer"
    trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn], args=cfg, train_dataset=ds,
                          peft_config=LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
                          **{tok_kw: tok})
    trainer.train()
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
