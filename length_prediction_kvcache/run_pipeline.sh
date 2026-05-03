#!/bin/bash
# Full length-prediction pipeline for one model.
# Assumes shared pool.jsonl exists.
# Skips labeling / SPRV-GT generation if their outputs already exist.
#
# Usage:
#   ./run_pipeline.sh qwen2.5-3b               # default: rank=64 qkvo, 5 epochs
#   ./run_pipeline.sh qwen2.5-7b r128 qkvo 5
#   MODEL=llama3.1-8b RANK=64 TARGETS=qkvo EPOCHS=5 ./run_pipeline.sh

set -e

MODEL="${1:-${MODEL:?model required}}"
RANK="${2:-${RANK:-64}}"
TARGETS="${3:-${TARGETS:-qkvo}}"
EPOCHS="${4:-${EPOCHS:-5}}"
TAG="r${RANK}_${TARGETS}_e${EPOCHS}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KVZIP=/home/gslee/workspace/kvcache/KVzip
DS=/home/gslee/workspace/webrtc/clean/dataset
PY=$KVZIP/.venv/bin/python3

LOG=$HERE/pipeline_${MODEL}_${TAG}.log
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date) pipeline: model=$MODEL tag=$TAG ==="

LABELED=$DS/raw_sources/length_pred/labeled_${MODEL}.jsonl
GT=$DS/decode_token_counts_${MODEL}.json

# STEP A — SPRV ground-truth decode lengths (per model)
# Treat symlink or non-empty file as done (legacy qwen2.5-3b).
if [ ! -e "$GT" ]; then
  echo "[A] Generating SPRV GT for $MODEL (~25min)..."
  $PY $KVZIP/hafs_count_decode_tokens.py --model "$MODEL" --output "$GT"
else
  n=$(python3 -c "import json; d=json.load(open('$GT')); print(len(d))")
  if [ "$n" -lt 600 ]; then
    echo "[A] GT partial ($n/600), resuming..."
    $PY $KVZIP/hafs_count_decode_tokens.py --model "$MODEL" --output "$GT"
  else
    echo "[A] GT already complete: $GT ($n)"
  fi
fi

# STEP B — Label training pool (3-shard parallel)
if [ ! -e "$LABELED" ]; then
  echo "[B] Labeling pool with $MODEL (3-shard, ~4-5h)..."
  PIDS=""
  for s in 0 1 2; do
    out_s=$HERE/tmp_label_${MODEL}_s${s}.jsonl
    log_s=$HERE/label_${MODEL}_s${s}.log
    : > "$log_s"
    nohup $PY $KVZIP/length_pred/02_qwen_label.py \
      --model "$MODEL" --shard $s --num-shards 3 \
      --output "$out_s" \
      > "$log_s" 2>&1 &
    PIDS="$PIDS $!"
  done
  wait $PIDS
  echo "[B] Shards done. Merging..."
  python3 - <<EOF
import json
from pathlib import Path
seen = {}
for s in [0,1,2]:
    p = Path(f"$HERE/tmp_label_${MODEL}_s{s}.jsonl")
    if not p.exists(): continue
    for line in open(p):
        try: d = json.loads(line)
        except Exception: continue
        seen[(d["source"], d["id"])] = d
with open("$LABELED", "w") as f:
    for d in seen.values():
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(f"Merged {len(seen)} → $LABELED")
EOF
  rm -f $HERE/tmp_label_${MODEL}_s*.jsonl
else
  n=$(wc -l < "$LABELED")
  echo "[B] Labels exist: $LABELED ($n samples)"
fi

# STEP C — Prepare SFT data
echo "[C] Preparing SFT..."
$PY $HERE/01_prepare.py --model "$MODEL"

# STEP D — Train LoRA
echo "[D] Training LoRA tag=$TAG..."
$PY $HERE/02_train.py --model "$MODEL" --rank "$RANK" --targets "$TARGETS" --epochs "$EPOCHS"

# STEP E — Eval with LoRA
echo "[E] Eval LoRA..."
$PY $HERE/03_eval.py --model "$MODEL" --tag "$TAG"

# STEP F — Eval baseline (no-LoRA)
echo "[F] Eval baseline..."
$PY $HERE/03_eval.py --model "$MODEL" --no-lora

# STEP G — Numeric baselines
echo "[G] Numeric baselines..."
$PY $HERE/04_baselines.py --model "$MODEL"

echo "=== $(date) DONE: $MODEL tag=$TAG ==="
