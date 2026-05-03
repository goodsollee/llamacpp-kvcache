#!/usr/bin/env python3
"""Train length-prediction LoRA, Zheng-style (response-only loss).

Key features:
  - Alpaca template with '### Response:\\n' delimiter
  - DataCollatorForCompletionOnlyLM: only response tokens get loss
  - LoRA r=16, q+v by default (Zheng used r=8; we bumped slightly)
  - Gradient checkpointing + bf16

Usage:
  python3 02_train.py --model qwen2.5-3b
  python3 02_train.py --model qwen2.5-3b --rank 64 --targets qkvo --epochs 5
"""
import argparse
import gc
import json
import time
from pathlib import Path
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM


class LossPrintCallback(TrainerCallback):
    """Force loss print every N steps — bypasses whatever swallows stdout."""
    def __init__(self, every=25):
        self.every = every

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if state.global_step == 0 or state.global_step % self.every == 0 or "train_loss" in logs:
            msg = f"[step {state.global_step}/{state.max_steps}] " + " ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in logs.items()
            )
            print(msg, flush=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_MAP, DATASETS, CKPT, RESPONSE_TEMPLATE

TARGET_MAP = {
    "qv": ["q_proj", "v_proj"],
    "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-3b", choices=list(MODEL_MAP))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--targets", default="qv", choices=list(TARGET_MAP))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--per-device-bs", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--tag", default=None, help="Run name suffix")
    args = parser.parse_args()

    model_id = MODEL_MAP[args.model]
    target_modules = TARGET_MAP[args.targets]
    tag = args.tag or f"r{args.rank}_{args.targets}_e{args.epochs}"

    print(f"\n{'='*60}")
    print(f"Model: {args.model} ({model_id})")
    print(f"LoRA: rank={args.rank}, target={target_modules}")
    print(f"Tag: {tag}")
    print(f"{'='*60}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="flash_attention_2", trust_remote_code=True,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # LoRA
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank * 2,
        target_modules=target_modules,
        lora_dropout=0.05,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # Data
    ds_dir = DATASETS / args.model
    if not (ds_dir / "train.jsonl").exists():
        raise FileNotFoundError(f"Run 01_prepare.py --model {args.model} first. Missing {ds_dir}")
    train_ds = load_dataset("json", data_files=str(ds_dir / "train.jsonl"), split="train")
    val_ds = load_dataset("json", data_files=str(ds_dir / "val.jsonl"), split="train")
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    # Response-only collator — this is the Zheng-style fix
    # Use token-id form for robust delimiter matching (avoids BPE variance)
    response_template_ids = tokenizer.encode(RESPONSE_TEMPLATE, add_special_tokens=False)
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template_ids,
        tokenizer=tokenizer,
    )

    # Output
    out_dir = CKPT / args.model / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        logging_steps=25,
        save_strategy="epoch",
        bf16=True,
        max_length=args.max_length,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="text",
        eval_strategy="no",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=[LossPrintCallback(every=25)],
    )

    t0 = time.time()
    trainer.train()
    t_min = (time.time() - t0) / 60

    model.save_pretrained(str(out_dir / "adapter"))
    tokenizer.save_pretrained(str(out_dir / "adapter"))

    # Save manifest
    result = {
        "model": args.model,
        "model_id": model_id,
        "tag": tag,
        "rank": args.rank,
        "target_modules": target_modules,
        "epochs": args.epochs,
        "lr": args.lr,
        "max_length": args.max_length,
        "per_device_bs": args.per_device_bs,
        "grad_accum": args.grad_accum,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_time_min": round(t_min, 2),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nDone in {t_min:.1f} min. Adapter: {out_dir/'adapter'}")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
