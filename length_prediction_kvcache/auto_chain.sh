#!/bin/bash
# Wait for Qwen-3B training → evals → Qwen-7B + Llama-8B GT (parallel) → full pipelines → final summary
#
# Usage: QWEN3B_PID=3113115 ./auto_chain.sh
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KVZIP=/home/gslee/workspace/kvcache/KVzip
DS=/home/gslee/workspace/webrtc/clean/dataset
PY=$KVZIP/.venv/bin/python3

QWEN3B_PID="${QWEN3B_PID:?QWEN3B_PID env var required}"

LOG=$HERE/auto_chain.log
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) Waiting for Qwen-3B PID $QWEN3B_PID ==="
while ps -p $QWEN3B_PID > /dev/null 2>&1; do
    sleep 60
done
echo "=== $(date) Qwen-3B training exited ==="

# Guard: adapter must exist
QWEN3B_ADAPTER=$HERE/checkpoints/qwen2.5-3b/r64_qkvo_e5/adapter
if [ ! -d "$QWEN3B_ADAPTER" ]; then
    echo "ERROR: Qwen-3B adapter missing at $QWEN3B_ADAPTER — training may have failed"
    exit 1
fi

# ─── Qwen-3B eval chain (serial) ────────────────────────────────────
echo "=== $(date) [A] Qwen-3B eval LoRA ==="
$PY $HERE/03_eval.py --model qwen2.5-3b --tag r64_qkvo_e5
echo "=== $(date) [B] Qwen-3B eval baseline ==="
$PY $HERE/03_eval.py --model qwen2.5-3b --no-lora
echo "=== $(date) [C] Qwen-3B numeric baselines ==="
$PY $HERE/04_baselines.py --model qwen2.5-3b
echo "=== $(date) [D] Qwen-3B summary ==="
$PY $HERE/05_summarize.py --models qwen2.5-3b

# ─── SPRV GT for Qwen-7B + Llama-8B (parallel) ──────────────────────
GT_Q7B=$DS/decode_token_counts_qwen2.5-7b.json
GT_L8B=$DS/decode_token_counts_llama3.1-8b.json

echo "=== $(date) [E] SPRV GT generation (parallel) ==="
PIDS=""
if [ ! -f "$GT_Q7B" ]; then
    nohup $PY $KVZIP/hafs_count_decode_tokens.py --model qwen2.5-7b --output "$GT_Q7B" \
        > $HERE/gt_qwen7b.log 2>&1 &
    PIDS="$PIDS $!"
    echo "  GT Qwen-7B PID $!"
fi
if [ ! -f "$GT_L8B" ]; then
    nohup $PY $KVZIP/hafs_count_decode_tokens.py --model llama3.1-8b --output "$GT_L8B" \
        > $HERE/gt_llama8b.log 2>&1 &
    PIDS="$PIDS $!"
    echo "  GT Llama-8B PID $!"
fi
[ -n "$PIDS" ] && wait $PIDS
echo "=== $(date) [E] SPRV GT done ==="

# ─── Qwen-7B full pipeline (rank=128 qkvo for ~1% trainable) ────────
echo "=== $(date) [F] Qwen-7B full pipeline (rank=128 qkvo) ==="
$HERE/run_pipeline.sh qwen2.5-7b 128 qkvo 5

# ─── Llama-8B full pipeline (rank=96 qkvo for ~1% trainable) ────────
echo "=== $(date) [G] Llama-8B full pipeline (rank=96 qkvo) ==="
$HERE/run_pipeline.sh llama3.1-8b 96 qkvo 5

# ─── Final 3-model comparison ───────────────────────────────────────
echo "=== $(date) [H] Final 3-model summary ==="
$PY $HERE/05_summarize.py

echo "=== $(date) ALL DONE ==="
