#!/bin/bash
#
# WCEP 1k-2k Benchmark Script
# Automatically starts llama.cpp server and runs benchmark
#
# Usage:
#   ./run_benchmark.sh -m /path/to/model.gguf
#   ./run_benchmark.sh -m /path/to/model.gguf -n 10  # Run 10 samples
#   ./run_benchmark.sh -m /path/to/model.gguf --ngl 0  # CPU only
#

set -e

# Default values
MODEL_PATH=""
N_GPU_LAYERS=99
CTX_SIZE=4096
PORT=8080
SAMPLES=""
N_PREDICT=512
LLAMA_SERVER=""
OUTPUT=""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_usage() {
    echo "Usage: $0 -m MODEL_PATH [OPTIONS]"
    echo ""
    echo "Required:"
    echo "  -m, --model PATH      Path to GGUF model file"
    echo ""
    echo "Options:"
    echo "  --ngl N               Number of GPU layers (default: 99)"
    echo "  -c, --ctx-size N      Context size (default: 4096)"
    echo "  -p, --port N          Server port (default: 8080)"
    echo "  -n, --samples N       Number of samples to run (default: all)"
    echo "  --n-predict N         Max tokens to generate (default: 512)"
    echo "  --llama-server PATH   Path to llama-server executable"
    echo "  -o, --output FILE     Save results to JSON file"
    echo "  -h, --help            Show this help"
    echo ""
    echo "Examples:"
    echo "  $0 -m ~/models/qwen2.5-7b-q8.gguf"
    echo "  $0 -m ~/models/qwen2.5-7b-q8.gguf -n 10 --ngl 99"
    echo "  $0 -m ~/models/qwen2.5-7b-q8.gguf --ngl 0  # CPU only"
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            MODEL_PATH="$2"
            shift 2
            ;;
        --ngl)
            N_GPU_LAYERS="$2"
            shift 2
            ;;
        -c|--ctx-size)
            CTX_SIZE="$2"
            shift 2
            ;;
        -p|--port)
            PORT="$2"
            shift 2
            ;;
        -n|--samples)
            SAMPLES="$2"
            shift 2
            ;;
        --n-predict)
            N_PREDICT="$2"
            shift 2
            ;;
        --llama-server)
            LLAMA_SERVER="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT="$2"
            shift 2
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Check required arguments
if [ -z "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Model path is required${NC}"
    print_usage
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo -e "${RED}Error: Model file not found: $MODEL_PATH${NC}"
    exit 1
fi

# Find llama-server
find_llama_server() {
    local paths=(
        "$LLAMA_SERVER"
        "$HOME/llama.cpp/build/bin/llama-server"
        "$HOME/llama.cpp/llama-server"
        "/usr/local/bin/llama-server"
        "./llama-server"
    )
    
    for p in "${paths[@]}"; do
        if [ -n "$p" ] && [ -x "$p" ]; then
            echo "$p"
            return 0
        fi
    done
    
    # Try which
    if command -v llama-server &> /dev/null; then
        which llama-server
        return 0
    fi
    
    return 1
}

# Find Python script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK_PY="$SCRIPT_DIR/benchmark_wcep.py"

if [ ! -f "$BENCHMARK_PY" ]; then
    echo -e "${YELLOW}benchmark_wcep.py not found locally, downloading...${NC}"
    curl -sL https://raw.githubusercontent.com/goodsollee/llamacpp-kvcache/master/benchmark_wcep.py -o "$SCRIPT_DIR/benchmark_wcep.py"
    BENCHMARK_PY="$SCRIPT_DIR/benchmark_wcep.py"
fi

# Find llama-server
LLAMA_SERVER=$(find_llama_server)
if [ -z "$LLAMA_SERVER" ]; then
    echo -e "${RED}Error: llama-server not found!${NC}"
    echo "Please specify --llama-server or add llama-server to PATH"
    exit 1
fi

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  WCEP 1k-2k Benchmark${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "Model:        ${GREEN}$MODEL_PATH${NC}"
echo -e "GPU Layers:   ${GREEN}$N_GPU_LAYERS${NC}"
echo -e "Context Size: ${GREEN}$CTX_SIZE${NC}"
echo -e "Port:         ${GREEN}$PORT${NC}"
echo -e "Server:       ${GREEN}$LLAMA_SERVER${NC}"
echo ""

# Check if port is already in use
if lsof -i:$PORT &> /dev/null; then
    echo -e "${YELLOW}Port $PORT is already in use. Checking if it's llama-server...${NC}"
    if curl -s "http://localhost:$PORT/health" &> /dev/null; then
        echo -e "${GREEN}llama-server is already running on port $PORT${NC}"
        SERVER_RUNNING=true
        SERVER_PID=""
    else
        echo -e "${RED}Port $PORT is in use by another process${NC}"
        exit 1
    fi
else
    SERVER_RUNNING=false
fi

# Cleanup function
cleanup() {
    if [ -n "$SERVER_PID" ]; then
        echo -e "\n${YELLOW}Stopping llama-server (PID: $SERVER_PID)...${NC}"
        kill $SERVER_PID 2>/dev/null || true
        wait $SERVER_PID 2>/dev/null || true
    fi
}
trap cleanup EXIT

# Start server if not running
if [ "$SERVER_RUNNING" = false ]; then
    echo -e "${YELLOW}Starting llama-server...${NC}"
    
    # Start server in background, completely suppress all output
    $LLAMA_SERVER \
        -m "$MODEL_PATH" \
        -ngl $N_GPU_LAYERS \
        -c $CTX_SIZE \
        --host 0.0.0.0 \
        --port $PORT \
        --log-disable \
        > /dev/null 2>&1 &
    
    SERVER_PID=$!
    
    # Wait for server to be ready
    echo -n "Waiting for server to start"
    for i in {1..120}; do
        # Check if server responds with 200 OK on health endpoint
        HEALTH=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$PORT/health" 2>/dev/null || echo "000")
        if [ "$HEALTH" = "200" ]; then
            echo -e " ${GREEN}Ready!${NC}"
            sleep 2  # Extra wait for model to fully load
            break
        fi
        
        # Check if process is still alive
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            echo -e " ${RED}Failed!${NC}"
            echo "Server process died. Check model path and GPU settings."
            exit 1
        fi
        
        echo -n "."
        sleep 1
    done
    
    # Final check
    if ! curl -s "http://localhost:$PORT/health" &> /dev/null; then
        echo -e " ${RED}Timeout!${NC}"
        exit 1
    fi
fi

echo ""
echo -e "${GREEN}Running benchmark...${NC}"
echo ""

# Build Python command
PY_CMD="python3 $BENCHMARK_PY --server http://localhost:$PORT"
PY_CMD="$PY_CMD --n-predict $N_PREDICT"

if [ -n "$SAMPLES" ]; then
    PY_CMD="$PY_CMD --samples $SAMPLES"
fi

if [ -n "$OUTPUT" ]; then
    PY_CMD="$PY_CMD --output $OUTPUT"
fi

# Run benchmark
$PY_CMD

echo ""
echo -e "${GREEN}Benchmark complete!${NC}"
