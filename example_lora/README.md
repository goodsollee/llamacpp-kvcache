# Create LoRA weight
python3 create_dummy_lora.py \
  -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf \
  -o llama3_test_lora.gguf \
  --empty

# 1. 기본 (매우 작음: ~130KB)
python3 create_dummy_lora.py \
  -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf \
  -o tiny_lora.gguf \
  --empty

# 2. Rank 증가 (중간: ~520KB)
python3 create_dummy_lora.py -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -o medium_lora.gguf -r 32 -a 64 --empty

# 3. 여러 레이어 (큼: ~2MB)
python3 create_dummy_lora.py \
  -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf \
  -o large_lora.gguf \
  -r 16 \
  -l 8 \
  --empty

# 4. 최대 크기 (매우 큼: ~100MB+)
python3 create_dummy_lora.py -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -o huge_lora.gguf -r 128 -a 256 -l 32 --empty
python3 create_dummy_lora.py -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -o huge_lora.gguf -r 16 -a 256 -l 32 --empty

python3 create_dummy_lora.py -m ../models/qwen2.5-7b/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf -o huge_lora.gguf -r 128 -a 256 -l 32 --empty

# run test

# 기본 실행
./build/example-lora -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -l llama3_test_lora.gguf

# 모든 옵션 지정
./build/example-lora -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -l llama3_test_lora.gguf -n 200 -ngl 999 "Write a story about a robot"

./build/example-lora -m ../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -l huge_lora.gguf -n 200 -ngl 999 "Write a story about a robot"

./build/example-lora -m ../models/qwen2.5-7b/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf -l huge_lora.gguf -n 200 -ngl 999 "Write a story about a robot"