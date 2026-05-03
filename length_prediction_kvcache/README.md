# length_prediction_kvcache

LoRA fine-tuning for predicting the length of an LLM's response to a
long-context prompt. Reuses the **SPRV dataset** (MuSiQue/QMSum/LongBench
labeled with actual decode lengths).

**Approach**: Zheng et al. NeurIPS'23 ("Response Length Perception and Sequence Scheduling"):

- Alpaca-style prompt with `### Instruction: / ### Input: / ### Response:` headers
- Target = decode length as an integer, generated as text
- **Response-only loss** via `DataCollatorForCompletionOnlyLM` — only tokens after `### Response:` contribute to loss

## Folder layout

```
length_prediction_kvcache/
├── common.py              # paths / template / metrics
├── 01_prepare.py          # labeled.jsonl → datasets/{model}/{train,val}.jsonl
├── 02_train.py            # LoRA + response-only loss
├── 03_eval.py             # SPRV eval (LoRA or baseline)
├── 04_baselines.py        # mean/median/linreg baselines
├── 05_summarize.py        # comparison table
├── run_pipeline.sh        # full pipeline for one model
├── datasets/{model}/*.jsonl
├── checkpoints/{model}/{tag}/adapter/
└── results/eval_*.json, baselines_*.json, comparison.md
```

Shared data lives under `/home/gslee/workspace/webrtc/clean/dataset/`:
- `manifest.json` — 600 SPRV contexts
- `decode_token_counts_{model}.json` — SPRV GT per model
- `raw_sources/length_pred/labeled_{model}.jsonl` — 3705 training labels per model
- `raw_sources/length_pred/pool.jsonl` — shared pool

## Supported models

| Short name | HF id |
|---|---|
| `qwen2.5-3b` | `Qwen/Qwen2.5-3B-Instruct` |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` |

## Quick start

```bash
# one model end-to-end (skips label + GT if they already exist)
./run_pipeline.sh qwen2.5-3b            # rank=64 qkvo, 5 epochs (default)
./run_pipeline.sh qwen2.5-7b 128 qkvo 5  # custom rank / targets / epochs
```

Step-wise:

```bash
PY=/home/gslee/workspace/kvcache/KVzip/.venv/bin/python3
$PY 01_prepare.py --model qwen2.5-3b
$PY 02_train.py  --model qwen2.5-3b --rank 64 --targets qkvo --epochs 5
$PY 03_eval.py   --model qwen2.5-3b --tag r64_qkvo_e5
$PY 03_eval.py   --model qwen2.5-3b --no-lora
$PY 04_baselines.py --model qwen2.5-3b
$PY 05_summarize.py
```

## LoRA configs

`--targets qv` → `q_proj, v_proj`, `--targets qkvo` → `q_proj, k_proj, v_proj, o_proj`.

Approximate trainable percentages on Qwen2.5-3B:

| rank | targets | trainable % |
|---|---|---|
| 16 | qv | 0.12% |
| 64 | qv | 0.48% |
| 32 | qkvo | 0.48% |
| **64** | **qkvo** | **0.95%** ← default ("~1%") |
| 128 | qkvo | 1.9% |

## Metrics (per task: qa / summ; per method)

- **MAE** (absolute error in tokens)
- **MAPE** (percentage error)
- **R²** (variance explained)
- **within-20%** (fraction of predictions within ±20% of GT)
- **parsed** (count of responses where an integer could be extracted)

Baselines: `mean` (train-set per-task mean), `median`, `log_linreg` (decode ~ a + b·log(ctx)).

## Expected timing (GH200 97GB)

| model | SPRV GT | Label pool | Train | Eval×2 | Total |
|---|---|---|---|---|---|
| qwen2.5-3b (reused) | — | — | ~1.5h | ~40m | **~2h** |
| qwen2.5-7b | ~25m | ~4-5h | ~2h | ~50m | **~7-8h** |
| llama3.1-8b | ~25m | ~4-5h | ~2h | ~50m | **~7-8h** |

## Design notes

- Training labels are **what the model actually decoded** with KV prune ratio=0.3
  (matching SPRV `decode_token_counts`). This gives apples-to-apples alignment
  between training and eval.
- Contexts are truncated to 6000 tokens (fits under `max_length=8192` with
  prompt overhead).
- Eval uses `max_new_tokens=8` — enough for any integer label up to the
  observed max (~384 tokens = 3 chars = 3 tokens).
- `DataCollatorForCompletionOnlyLM` is critical: without it, the 2-3 response
  tokens get diluted by ~3000 context tokens and the LoRA only learns the output
  format, not the numerical value.
