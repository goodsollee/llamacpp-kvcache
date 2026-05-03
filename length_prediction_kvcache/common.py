"""Shared paths, template, and metrics for length_prediction_kvcache.

Zheng et al. (NeurIPS'23) style: Alpaca template, response-only loss.
"""
from pathlib import Path

# ─── Paths ─────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent  # length_prediction_kvcache/
CKPT = REPO / "checkpoints"
DATASETS = REPO / "datasets"  # per-model train/val jsonl (written by 01_prepare)

# Shared data (re-used across models)
DS_ROOT = Path("/home/gslee/workspace/webrtc/clean/dataset")
MANIFEST = DS_ROOT / "manifest.json"
RAW_LABELED_DIR = DS_ROOT / "raw_sources/length_pred"  # labeled_{model}.jsonl
SPRV_GT_TEMPLATE = "decode_token_counts_{model}.json"  # under DS_ROOT

# Results
RESULTS = REPO / "results"

# ─── Model registry ─────────────────────────────────────────────────
MODEL_MAP = {
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
}

# ─── Zheng-style Alpaca template ────────────────────────────────────
# We explicitly use Alpaca instruction/input/response structure so that
# DataCollatorForCompletionOnlyLM can reliably mask out everything before
# "### Response:".
INSTR = ("Estimate the number of tokens the response will contain for the "
         "following prompt. Reply with an integer only.")

PROMPT_TMPL = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instr}\n\n"
    "### Input:\n{inp}\n\n"
    "### Response:\n"
)

# Response delimiter used for the collator
RESPONSE_TEMPLATE = "### Response:\n"


def build_input(context: str, question: str, task: str) -> str:
    """Build the Alpaca 'input' field for one sample."""
    if task == "qa":
        return f"{context}\n\nQ: {question}"
    # summ
    return f"{context}\n\nTask: Please summarize the previous context."


def build_prompt(context: str, question: str, task: str) -> str:
    """Full Alpaca-formatted prompt up to (and including) '### Response:\\n'."""
    return PROMPT_TMPL.format(
        instr=INSTR,
        inp=build_input(context, question, task),
    )


def build_sft_text(context: str, question: str, task: str, label_int: int) -> str:
    """Training text: prompt + label integer + EOS."""
    return build_prompt(context, question, task) + f"{label_int}"


# ─── Metrics ────────────────────────────────────────────────────────
def compute_metrics(pairs):
    """pairs: list of (pred, gt). Returns MAE, MAPE, R², within-20% dict."""
    valid = [(p, g) for p, g in pairs if p is not None]
    if not valid:
        return {"n": len(pairs), "parsed": 0}
    preds = [p for p, _ in valid]
    gts = [g for _, g in valid]
    mae = sum(abs(p - g) for p, g in valid) / len(valid)
    mape = sum(abs(p - g) / max(g, 1) for p, g in valid) / len(valid) * 100
    mean_gt = sum(gts) / len(gts)
    ss_tot = sum((g - mean_gt) ** 2 for g in gts)
    ss_res = sum((g - p) ** 2 for p, g in valid)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    within20 = sum(1 for p, g in valid if abs(p - g) / max(g, 1) <= 0.2) / len(valid) * 100
    return {
        "n": len(pairs),
        "parsed": len(valid),
        "MAE": round(mae, 2),
        "MAPE_pct": round(mape, 2),
        "R2": round(r2, 4),
        "within_20pct": round(within20, 2),
        "mean_pred": round(sum(preds) / len(preds), 1),
        "mean_gt": round(mean_gt, 1),
    }


def parse_int(text: str):
    import re
    m = re.search(r"-?\d+", text)
    if m:
        try:
            return int(m.group())
        except ValueError:
            return None
    return None


def labeled_path(model_short: str) -> Path:
    """Per-model labeled.jsonl, with legacy fallback for qwen2.5-3b."""
    p = RAW_LABELED_DIR / f"labeled_{model_short}.jsonl"
    return p if p.exists() else RAW_LABELED_DIR / "labeled.jsonl"


def sprv_gt_path(model_short: str) -> Path:
    """Per-model SPRV decode_tokens JSON, with legacy fallback."""
    p = DS_ROOT / SPRV_GT_TEMPLATE.format(model=model_short)
    return p if p.exists() else DS_ROOT / "decode_token_counts.json"
