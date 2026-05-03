#!/usr/bin/env python3
"""Build per-model Alpaca-formatted SFT dataset from labeled.jsonl.

Input: dataset/raw_sources/length_pred/labeled_{model}.jsonl
Output: length_prediction_kvcache/datasets/{model}/{train,val}.jsonl
          (each line: {"text": "...<prompt>...{N}", "decode_tokens": N, "task": ..., ...})

Train text format (Zheng-style, for DataCollatorForCompletionOnlyLM):
  Below is an instruction that describes a task...
  ### Instruction:
  Estimate the number of tokens ...
  ### Input:
  {context}
  Q: {question}
  ### Response:
  {label_int}
"""
import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    MODEL_MAP, DATASETS, labeled_path,
    build_prompt, build_sft_text,
)

SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-3b", choices=list(MODEL_MAP))
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--max-ctx-tokens", type=int, default=6000)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL_MAP[args.model], trust_remote_code=True)
    lp = labeled_path(args.model)
    print(f"Loading: {lp}")

    entries = [json.loads(line) for line in open(lp)]
    print(f"Loaded: {len(entries)}")

    # Truncate long contexts (tokenize, clip, decode)
    trunc = 0
    for e in entries:
        ids = tok.encode(e["context"], add_special_tokens=False)
        if len(ids) > args.max_ctx_tokens:
            e["context"] = tok.decode(ids[: args.max_ctx_tokens], skip_special_tokens=True)
            trunc += 1
    print(f"Truncated {trunc} to {args.max_ctx_tokens} tokens")

    # Format each sample
    formatted = []
    for e in entries:
        text = build_sft_text(e["context"], e.get("question", ""), e["task"], e["decode_tokens"])
        formatted.append({
            "text": text,
            "decode_tokens": e["decode_tokens"],
            "task": e["task"],
            "source": e["source"],
            "id": e["id"],
            "context_tokens": e.get("context_tokens_actual", e.get("context_tokens", -1)),
        })

    rng = random.Random(SEED)
    rng.shuffle(formatted)
    n_val = max(1, int(len(formatted) * args.val_frac))
    val = formatted[:n_val]
    train = formatted[n_val:]

    out_dir = DATASETS / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train.jsonl", "w") as f:
        for e in train:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(out_dir / "val.jsonl", "w") as f:
        for e in val:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    from collections import Counter
    import statistics
    decs = [e["decode_tokens"] for e in train]
    print(f"\nTrain: {len(train)}  Val: {len(val)}")
    print(f"Task mix: {dict(Counter(e['task'] for e in train))}")
    print(f"decode_tokens (train): mean={statistics.mean(decs):.1f} "
          f"median={statistics.median(decs):.0f} "
          f"p95={sorted(decs)[int(len(decs)*0.95)]} max={max(decs)}")
    print(f"Saved: {out_dir}")

    # Show one sample for sanity
    print("\nSample prompt (first 800 chars of user portion):")
    prompt = build_prompt(train[0]["text"].split("### Response:")[0], "", "qa").split("### Input:")[0] + "..."
    # simpler: just show first training text
    t = train[0]["text"]
    idx = t.find("### Response:")
    print("  ...(input truncated)...")
    print("  " + t[idx:])


if __name__ == "__main__":
    main()
