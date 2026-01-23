#!/bin/bash
# Full experiment pipeline - 3 models × 2 datasets × 5 sets × 100 repeats

cd /home/juheon/webrtc/src/third_party/llamacpp-kvcache/datasets
LOG_DIR="logs_$(date +%Y%m%d_%H%M%S)"
mkdir -p $LOG_DIR

echo "=== Starting Full Experiment Pipeline ===" | tee $LOG_DIR/main.log
echo "Start time: $(date)" | tee -a $LOG_DIR/main.log

# Model 1: Qwen2.5-3B
echo "[1/6] Qwen2.5-3B + MultiDoc2Dial" | tee -a $LOG_DIR/main.log
python3 run_dataset_pipeline.py --model qwen2.5_3b --dataset multidoc2dial --sets 0,1,2,3,4 --repeats 100 2>&1 | tee $LOG_DIR/qwen3b_multidoc.log
echo "Completed at $(date)" | tee -a $LOG_DIR/main.log

echo "[2/6] Qwen2.5-3B + WCEP" | tee -a $LOG_DIR/main.log
python3 run_dataset_pipeline.py --model qwen2.5_3b --dataset wcep --sets 0,1,2,3,4 --repeats 100 2>&1 | tee $LOG_DIR/qwen3b_wcep.log
echo "Completed at $(date)" | tee -a $LOG_DIR/main.log

# Model 2: Qwen2.5-7B
echo "[3/6] Qwen2.5-7B + MultiDoc2Dial" | tee -a $LOG_DIR/main.log
python3 run_dataset_pipeline.py --model qwen2.5_7b --dataset multidoc2dial --sets 0,1,2,3,4 --repeats 100 2>&1 | tee $LOG_DIR/qwen7b_multidoc.log
echo "Completed at $(date)" | tee -a $LOG_DIR/main.log

echo "[4/6] Qwen2.5-7B + WCEP" | tee -a $LOG_DIR/main.log
python3 run_dataset_pipeline.py --model qwen2.5_7b --dataset wcep --sets 0,1,2,3,4 --repeats 100 2>&1 | tee $LOG_DIR/qwen7b_wcep.log
echo "Completed at $(date)" | tee -a $LOG_DIR/main.log

# Model 3: Llama3-8B
echo "[5/6] Llama3-8B + MultiDoc2Dial" | tee -a $LOG_DIR/main.log
python3 run_dataset_pipeline.py --model llama3_8b --dataset multidoc2dial --sets 0,1,2,3,4 --repeats 100 2>&1 | tee $LOG_DIR/llama3_multidoc.log
echo "Completed at $(date)" | tee -a $LOG_DIR/main.log

echo "[6/6] Llama3-8B + WCEP" | tee -a $LOG_DIR/main.log
python3 run_dataset_pipeline.py --model llama3_8b --dataset wcep --sets 0,1,2,3,4 --repeats 100 2>&1 | tee $LOG_DIR/llama3_wcep.log
echo "Completed at $(date)" | tee -a $LOG_DIR/main.log

echo "=== All Experiments Complete ===" | tee -a $LOG_DIR/main.log
echo "End time: $(date)" | tee -a $LOG_DIR/main.log
