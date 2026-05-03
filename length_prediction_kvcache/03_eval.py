#!/usr/bin/env python3
"""Evaluate length-prediction LoRA on SPRV (600 samples).

Usage:
  python3 03_eval.py --model qwen2.5-3b --tag r64_qkvo_e5          # with LoRA
  python3 03_eval.py --model qwen2.5-3b --no-lora                  # baseline

Output: results/eval_{model}_{tag_or_baseline}.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    MODEL_MAP, CKPT, RESULTS, MANIFEST, DS_ROOT,
    build_prompt, parse_int, compute_metrics, sprv_gt_path,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-3b", choices=list(MODEL_MAP))
    parser.add_argument("--tag", default=None, help="LoRA run tag (dir name under checkpoints/{model}/)")
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--max-ctx-tokens", type=int, default=6000)
    args = parser.parse_args()

    if not args.no_lora and not args.tag:
        # Try to find only-tag
        cands = list((CKPT / args.model).glob("*/adapter")) if (CKPT / args.model).exists() else []
        if len(cands) == 1:
            args.tag = cands[0].parent.name
            print(f"Auto-picked tag: {args.tag}")
        else:
            raise SystemExit(f"Pass --tag (available: {[c.parent.name for c in cands]})")

    model_id = MODEL_MAP[args.model]
    print(f"Loading base {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="flash_attention_2", trust_remote_code=True,
    )

    if args.no_lora:
        run_tag = "baseline"
    else:
        from peft import PeftModel
        adapter_path = CKPT / args.model / args.tag / "adapter"
        print(f"Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))
        run_tag = args.tag
    model.eval()

    # Data
    with open(MANIFEST) as f:
        manifest = json.load(f)
    gt_file = sprv_gt_path(args.model)
    print(f"SPRV GT: {gt_file}")
    with open(gt_file) as f:
        gt_data = json.load(f)

    entries = sorted(manifest.items())
    results = []
    t0 = time.time()

    for i, (ctx_id, info) in enumerate(entries):
        ctx_text = (DS_ROOT / info["context_file"]).read_text(encoding="utf-8")
        question = info.get("question", "")
        task = "qa" if info["dataset"] == "qa_short" else "summ"

        # Truncate to match training
        ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        if len(ids) > args.max_ctx_tokens:
            ctx_text = tokenizer.decode(ids[: args.max_ctx_tokens], skip_special_tokens=True)

        prompt = build_prompt(ctx_text, question, task)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=args.max_new,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        pred = parse_int(response)
        gt = gt_data[ctx_id]["decode_tokens"]
        results.append({
            "ctx_id": ctx_id, "task": task, "pred": pred, "gt": gt, "raw": response[:80],
        })

        if (i + 1) % 50 == 0:
            parsed = sum(1 for r in results if r["pred"] is not None)
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(entries) - i - 1)
            print(f"  [{i+1}/{len(entries)}] parsed={parsed} ETA={eta/60:.1f}min")

        del input_ids, out
        torch.cuda.empty_cache()

    # Per-task + overall metrics
    by_task = {"qa": [], "summ": []}
    for r in results:
        by_task[r["task"]].append((r["pred"], r["gt"]))
    all_pairs = [(r["pred"], r["gt"]) for r in results]
    metrics = {
        "overall": compute_metrics(all_pairs),
        "qa": compute_metrics(by_task["qa"]),
        "summ": compute_metrics(by_task["summ"]),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"eval_{args.model}_{run_tag}.json"
    with open(out_path, "w") as f:
        json.dump({
            "model": args.model,
            "tag": run_tag,
            "no_lora": args.no_lora,
            "metrics": metrics,
            "time_min": round((time.time() - t0) / 60, 2),
            "n": len(results),
            "results": results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Eval [{args.model} / {run_tag}]")
    print(f"{'='*60}")
    for split, m in metrics.items():
        print(f"  {split:>8s}: {m}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
