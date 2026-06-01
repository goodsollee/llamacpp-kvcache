#!/usr/bin/env python3
"""
Phase 0 gate: verify HF (KVzip) and llama.cpp tokenizers agree on the CONTEXT
tokens, so a KVzip mask position i maps to llama.cpp KV cell i + bos_offset.

KVzip side (model/wrapper.py:encode):
    tokenizer.encode(text, add_special_tokens=False)   # no BOS, context only
    KVzip's `valid` mask covers exactly these ctx tokens (sink/sys-prompt excluded).

llama.cpp side (LLMEngine::save_kvcache -> tokenize(prompt, add_bos=true)):
    [BOS] + tokenize(context)                           # BOS prepended

So the expected relation is:
    llama_ids == [BOS] + hf_ctx_ids        => bos_offset = 1
    (i.e. llama_ids[1:] == hf_ctx_ids)

If that holds for every probe context, the integration can safely use
bos_offset=1 and keep llama cell 0 (BOS) always.

Usage:
    python3 verify_tokenizer_align.py \
        --hf Qwen/Qwen2.5-3B-Instruct \
        --gguf models/qwen2.5-3b-instruct-q4_0.gguf \
        --llama-tokenize llama.cpp/build_libcxx/bin/llama-tokenize \
        --contexts ../../../dataset/contexts/qa_short/qa_0000.txt [more.txt ...]
"""
import argparse
import subprocess
import sys
from pathlib import Path


def hf_ctx_ids(hf_model: str, text: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_model)
    # Mirror KVzip wrapper.encode: add_special_tokens=False
    return tok.encode(text, add_special_tokens=False)


def llama_ids(bin_path: str, gguf: str, text_file: str, no_bos: bool):
    cmd = [bin_path, "-m", gguf, "--ids", "-f", text_file,
           "--no-escape", "--log-disable"]
    if no_bos:
        cmd.append("--no-bos")
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        print(f"[err] llama-tokenize failed:\n{out.stderr[-2000:]}", file=sys.stderr)
        sys.exit(2)
    # Output is a Python-parseable list like "[1, 2, 3]" possibly spanning lines.
    s = out.stdout.strip()
    lb, rb = s.find("["), s.rfind("]")
    if lb < 0 or rb < 0:
        print(f"[err] could not parse ids from output:\n{s[:500]}", file=sys.stderr)
        sys.exit(2)
    import ast
    return ast.literal_eval(s[lb:rb + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--llama-tokenize", required=True)
    ap.add_argument("--contexts", nargs="+", required=True)
    args = ap.parse_args()

    all_ok = True
    results = []
    for ctx_path in args.contexts:
        text = Path(ctx_path).read_text(encoding="utf-8")
        hf = hf_ctx_ids(args.hf, text)
        lc_bos = llama_ids(args.llama_tokenize, args.gguf, ctx_path, no_bos=False)
        lc_nobos = llama_ids(args.llama_tokenize, args.gguf, ctx_path, no_bos=True)

        name = Path(ctx_path).name
        print(f"\n=== {name} ===")
        print(f"  HF (no special) : {len(hf)} tokens, head={hf[:8]}")
        print(f"  llama (+bos)    : {len(lc_bos)} tokens, head={lc_bos[:8]}")
        print(f"  llama (--no-bos): {len(lc_nobos)} tokens, head={lc_nobos[:8]}")

        # `save_kvcache` uses add_bos=true, so the cells that land in the KV cache
        # come from `lc_bos`. The KVzip mask covers exactly the HF context tokens.
        # Determine how many leading cells in lc_bos precede the context, i.e. the
        # offset to add to every KVzip mask position.
        offset = None
        for off in (0, 1):
            if len(lc_bos) == len(hf) + off and lc_bos[off:] == hf:
                offset = off
                break

        if offset is None:
            all_ok = False
            print("  llama(+bos) does NOT contain HF ctx as a 0/1-offset suffix.")
            ref, cmp = hf, lc_nobos
            for i, (a, b) in enumerate(zip(ref, cmp)):
                if a != b:
                    print(f"  >>> first mismatch (no-bos) at idx {i}: HF={a} llama={b}")
                    print(f"      HF  ctx[{i-2}:{i+3}]={ref[max(0,i-2):i+3]}")
                    print(f"      llm ctx[{i-2}:{i+3}]={cmp[max(0,i-2):i+3]}")
                    break
        else:
            print(f"  llama(+bos) == HF ctx with bos_offset = {offset}  "
                  f"({'BOS prepended' if offset else 'no BOS — Qwen2.5'})")
            results.append(offset)

    print("\n" + "=" * 50)
    if all_ok and len(set(results)) == 1:
        off = results[0]
        print(f"RESULT: PASS — bos_offset={off}. "
              + (f"Keep llama cell 0..{off-1}; mask pos i -> cell i+{off}."
                 if off else "Mask pos i -> KV cell i (1:1, no offset)."))
        print(f"BOS_OFFSET={off}")
        sys.exit(0)
    elif all_ok:
        print(f"RESULT: FAIL — inconsistent offset across contexts: {results}. Inspect.")
        sys.exit(1)
    else:
        print("RESULT: FAIL — tokenizers diverge on context tokens. STOP and inspect.")
        sys.exit(1)


if __name__ == "__main__":
    main()
