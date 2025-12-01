# how to run

./main -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -n 5 -ngl 100

./save_kvcache -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -ngl 100

./run_sequence -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -ngl 100

./run_sequence_distributed -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -ngl 100