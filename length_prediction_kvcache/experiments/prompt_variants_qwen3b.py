#!/usr/bin/env python3
"""Compare prompt variants on Qwen-3B base (no LoRA) for length prediction.

Goal: reduce error from baseline by better prompting.
- v0: current Alpaca template (baseline)
- v1: clearer zero-shot with range hint
- v2: chat template + clear system prompt
- v3: 3-shot (examples from train set)
- v4: CoT then integer

Evaluate on SPRV summarization 300 + QA 300.
Write results to results/prompt_variants_qwen3b.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import MODEL_MAP, DS_ROOT, MANIFEST, compute_metrics, parse_int

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODEL_SHORT = "qwen2.5-3b"

# Typical length hints from training dist
HINTS = {
    "qa": "Typical answers range from 1 to 120 tokens.",
    "summ": "Typical summaries range from 70 to 380 tokens.",
}


def build_input(ctx, q, task):
    return f"{ctx}\n\nQ: {q}" if task == "qa" else f"{ctx}\n\nTask: Please summarize the previous context."


def v0_alpaca(ctx, q, task):
    inp = build_input(ctx, q, task)
    return (
        "Below is an instruction that describes a task, paired with an input that "
        "provides further context. Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n"
        "Estimate the number of tokens the response will contain for the following prompt. "
        "Reply with an integer only.\n\n"
        f"### Input:\n{inp}\n\n"
        "### Response:\n"
    )


def v1_explicit(ctx, q, task):
    inp = build_input(ctx, q, task)
    return (
        "You are a helper that predicts the length of a future LLM response. "
        f"{HINTS[task]} Respond with ONLY a single integer, no explanation.\n\n"
        f"Input:\n{inp}\n\n"
        "Predicted number of tokens: "
    )


def v2_chat(tokenizer, ctx, q, task):
    messages = [
        {"role": "system", "content":
            f"You are a length predictor. Given a prompt, output a single integer estimating how many tokens "
            f"the response will have. {HINTS[task]} Output ONLY the integer, nothing else."},
        {"role": "user", "content": build_input(ctx, q, task)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def v2a_chat_minimal(tokenizer, ctx, q, task):
    """Role only, no numeric range."""
    messages = [
        {"role": "system", "content":
            "You are a length predictor. Given a prompt, estimate how many tokens "
            "the response will contain. Output ONLY a single integer."},
        {"role": "user", "content": build_input(ctx, q, task)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def v2b_chat_reasoning(tokenizer, ctx, q, task):
    """Task-awareness hint but no numeric range leak."""
    messages = [
        {"role": "system", "content":
            "You predict response length in tokens. Consider the task type (short factual "
            "answers vs long summaries or explanations) and the complexity of the prompt. "
            "Output ONLY a single integer (the estimated number of tokens)."},
        {"role": "user", "content": build_input(ctx, q, task)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def v2c_chat_broad_range(tokenizer, ctx, q, task):
    """Task-agnostic wide range (covers QA+Summ both)."""
    messages = [
        {"role": "system", "content":
            "You are a length predictor. Given a prompt, estimate how many tokens "
            "the response will contain; responses typically range from 1 to 400 tokens "
            "depending on task type. Output ONLY a single integer."},
        {"role": "user", "content": build_input(ctx, q, task)},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def v3_fewshot(ctx, q, task):
    inp = build_input(ctx, q, task)
    examples = {
        "qa": (
            "Q: What year did World War II end?\n"
            "### Response: 45\n\n"
            "Q: Which company acquired Pixar?\n"
            "### Response: 8\n\n"
        ),
        "summ": (
            "[short meeting transcript]\nTask: summarize\n"
            "### Response: 150\n\n"
            "[long meeting transcript]\nTask: summarize\n"
            "### Response: 220\n\n"
        ),
    }
    return (
        "Predict the number of tokens an LLM response will contain. Reply with integer only.\n\n"
        f"### Examples:\n{examples[task]}"
        f"### Input:\n{inp}\n\n"
        "### Response: "
    )


def v4_cot(tokenizer, ctx, q, task):
    messages = [
        {"role": "user", "content":
            f"{build_input(ctx, q, task)}\n\n"
            f"First, briefly think about how long a typical response would be. "
            f"Then on the last line, output ONLY a single integer (the predicted token count)."},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_last_int(text):
    """Find LAST integer in text (more robust for CoT)."""
    ints = re.findall(r"-?\d+", text)
    if ints:
        try:
            return int(ints[-1])
        except ValueError:
            pass
    return None


def run_variant(name, prompt_fn, tokenizer, model, entries, gt_data, max_new=8, parse=parse_int, sample_k=None):
    out = []
    t0 = time.time()
    if sample_k:
        import random
        rng = random.Random(42)
        ent = list(entries)
        rng.shuffle(ent)
        entries = ent[:sample_k]

    needs_tokenizer = name in ("v2", "v2a", "v2b", "v2c", "v4")

    for i, (ctx_id, info) in enumerate(entries):
        ctx_text = (DS_ROOT / info["context_file"]).read_text(encoding="utf-8")
        # Truncate
        ids = tokenizer.encode(ctx_text, add_special_tokens=False)
        if len(ids) > 6000:
            ctx_text = tokenizer.decode(ids[:6000], skip_special_tokens=True)
        task = "qa" if info["dataset"] == "qa_short" else "summ"
        if needs_tokenizer:
            prompt = prompt_fn(tokenizer, ctx_text, info.get("question", ""), task)
        else:
            prompt = prompt_fn(ctx_text, info.get("question", ""), task)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        with torch.no_grad():
            o = model.generate(input_ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tokenizer.eos_token_id)
        resp = tokenizer.decode(o[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
        pred = parse(resp)
        out.append({"ctx_id": ctx_id, "task": task, "pred": pred, "gt": gt_data[ctx_id]["decode_tokens"],
                    "raw": resp[:120]})
        if (i+1) % 50 == 0:
            pr = sum(1 for x in out if x["pred"] is not None)
            print(f"  [{name}] [{i+1}/{len(entries)}] parsed={pr} ETA={(time.time()-t0)/(i+1)*(len(entries)-i-1)/60:.1f}min")
        del input_ids, o
        torch.cuda.empty_cache()

    by_task = {"qa": [], "summ": []}
    for r in out:
        by_task[r["task"]].append((r["pred"], r["gt"]))
    all_pairs = [(r["pred"], r["gt"]) for r in out]
    return {
        "overall": compute_metrics(all_pairs),
        "qa": compute_metrics(by_task["qa"]),
        "summ": compute_metrics(by_task["summ"]),
        "n_samples": len(out),
        "time_min": round((time.time() - t0) / 60, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new", type=int, default=8)
    parser.add_argument("--sample-k", type=int, default=None, help="Subsample for quick test (per variant)")
    parser.add_argument("--variants", nargs="+", default=["v0", "v1", "v2", "v3", "v4"])
    args = parser.parse_args()

    mid = MODEL_MAP[MODEL_SHORT]
    print(f"Loading {mid}...")
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        mid, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="flash_attention_2", trust_remote_code=True,
    )
    model.eval()

    with open(MANIFEST) as f:
        manifest = json.load(f)
    gt_data = json.load(open(DS_ROOT / f"decode_token_counts_{MODEL_SHORT}.json"))
    entries = sorted(manifest.items())
    print(f"Total SPRV contexts: {len(entries)}")

    results = {}
    for v in args.variants:
        print(f"\n=== Running {v} ===")
        max_new = args.max_new
        parse = parse_int
        if v == "v0":
            fn = v0_alpaca
        elif v == "v1":
            fn = v1_explicit
        elif v == "v2":
            fn = v2_chat
        elif v == "v2a":
            fn = v2a_chat_minimal
        elif v == "v2b":
            fn = v2b_chat_reasoning
        elif v == "v2c":
            fn = v2c_chat_broad_range
        elif v == "v3":
            fn = v3_fewshot
        elif v == "v4":
            fn = v4_cot
            max_new = 80  # CoT needs more space
            parse = parse_last_int
        else:
            print(f"Unknown: {v}"); continue
        results[v] = run_variant(v, fn, tok, model, entries, gt_data,
                                  max_new=max_new, parse=parse, sample_k=args.sample_k)

    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = "prompt_variants_qwen3b" + (f"_k{args.sample_k}" if args.sample_k else "")
    out_path = RESULTS / f"{tag}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print(f"\n{'='*66}")
    print(f"{'Variant':<6s} {'Split':<8s} {'MAE':>7s} {'MAPE%':>7s} {'R²':>7s} {'w20%':>7s} {'parsed':>10s}")
    print("-"*66)
    for v in args.variants:
        r = results.get(v, {})
        for sp in ["overall", "qa", "summ"]:
            m = r.get(sp, {})
            parsed_str = f"{m.get('parsed', 0)}/{m.get('n', 0)}"
            if "MAE" in m:
                print(f"{v:<6s} {sp:<8s} {m['MAE']:>7.1f} {m['MAPE_pct']:>7.1f} {m['R2']:>7.3f} {m['within_20pct']:>7.1f} {parsed_str:>10s}")
            else:
                print(f"{v:<6s} {sp:<8s} {'—':>7s} {'—':>7s} {'—':>7s} {'—':>7s} {parsed_str:>10s}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
