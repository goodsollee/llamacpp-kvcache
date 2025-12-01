## How to run

./main -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -n 5 -ngl 100

./save_kvcache -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -ngl 100
./save_kvcache -m ../../models/qwen2.5-7b/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf -ngl 100

./run_sequence -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -ngl 100

./run_sequence_distributed -m ../../models/llama3-8b/Meta-Llama-3-8B-Instruct.Q8_0.gguf -ngl 100
./run_sequence_distributed -m ../../models/qwen2.5-7b/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf -ngl 100

./agent_main -m ../../models/qwen2.5-7b/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf -ngl 100


## Download model weights

wget https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf
wget https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct.Q8_0.gguf
wget https://huggingface.co/QuantFactory/Llama-3.2-3B-GGUF/tree/main/Llama-3.2-3B.Q8_0.gguf
wget https://huggingface.co/mradermacher/Llama-3-14B-Instruct-v1-GGUF/resolve/main/Llama-3-14B-Instruct-v1.Q8_0.gguf

wget https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf
wget https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf
wget https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q8_0-00002-of-00003.gguf
wget https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q8_0-00003-of-00003.gguf