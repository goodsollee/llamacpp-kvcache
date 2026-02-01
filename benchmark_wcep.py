#!/usr/bin/env python3
"""
WCEP 1k-2k Benchmark Script for llama.cpp
Measures prefill and decode performance with concise summarization query.

Usage:
    python benchmark_wcep.py --model /path/to/model.gguf
    python benchmark_wcep.py --model /path/to/model.gguf --n-gpu-layers 99
    python benchmark_wcep.py --server http://localhost:8080  # Use existing server
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional
import signal

# Try to import requests for server mode
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# Model KV cache parameters (can be overridden via --model-config)
# Default: Qwen2.5-7B
MODEL_CONFIGS = {
    'qwen2.5-7b': {'n_layers': 28, 'n_kv_heads': 4, 'head_dim': 128, 'dtype_bytes': 2},
    'qwen2.5-3b': {'n_layers': 36, 'n_kv_heads': 2, 'head_dim': 128, 'dtype_bytes': 2},
    'qwen2.5-32b': {'n_layers': 64, 'n_kv_heads': 8, 'head_dim': 128, 'dtype_bytes': 2},
    'llama3-8b': {'n_layers': 32, 'n_kv_heads': 8, 'head_dim': 128, 'dtype_bytes': 2},
    'llama3-70b': {'n_layers': 80, 'n_kv_heads': 8, 'head_dim': 128, 'dtype_bytes': 2},
}
DEFAULT_MODEL = 'qwen2.5-7b'


def calc_kv_cache_mb(n_tokens: int, model_config: dict) -> float:
    """Calculate KV cache size in MB.
    KV cache = n_tokens * n_layers * 2(K+V) * n_kv_heads * head_dim * dtype_bytes
    """
    size_bytes = (n_tokens * 
                  model_config['n_layers'] * 
                  2 *  # K and V
                  model_config['n_kv_heads'] * 
                  model_config['head_dim'] * 
                  model_config['dtype_bytes'])
    return size_bytes / (1024 * 1024)


def find_wcep_data():
    """Find WCEP 1k-2k dataset file."""
    possible_paths = [
        Path(__file__).parent / "datasets/length_prediction/data/wcep_test_with_actual_lengths.json",
        Path.home() / "webrtc/src/third_party/llamacpp-kvcache/datasets/length_prediction/data/wcep_test_with_actual_lengths.json",
        Path("wcep_test_with_actual_lengths.json"),
    ]
    
    for p in possible_paths:
        if p.exists():
            return p
    
    # Try to download from GitHub
    print("WCEP data not found locally. Downloading from GitHub...")
    url = "https://raw.githubusercontent.com/goodsollee/llamacpp-kvcache/master/datasets/length_prediction/data/wcep_test_with_actual_lengths.json"
    try:
        import urllib.request
        local_path = Path("wcep_test_with_actual_lengths.json")
        urllib.request.urlretrieve(url, local_path)
        print(f"Downloaded to {local_path}")
        return local_path
    except Exception as e:
        print(f"Failed to download: {e}")
        return None


def find_llama_cli():
    """Find llama-cli or llama.cpp main executable."""
    possible_paths = [
        Path.home() / "llama.cpp/build/bin/llama-cli",
        Path.home() / "llama.cpp/llama-cli",
        Path.home() / "llama.cpp/main",
        Path("/usr/local/bin/llama-cli"),
        Path("./llama-cli"),
        Path("./main"),
    ]
    
    for p in possible_paths:
        if p.exists():
            return p
    
    # Try which command
    try:
        result = subprocess.run(["which", "llama-cli"], capture_output=True, text=True)
        if result.returncode == 0:
            return Path(result.stdout.strip())
    except:
        pass
    
    return None


def build_prompt(context: str) -> str:
    """Build the summarization prompt."""
    return f"""<|im_start|>system
You are a helpful assistant that provides concise summaries.<|im_end|>
<|im_start|>user
Please provide a concise summary of the following news articles:

{context}

Summarize it concisely.<|im_end|>
<|im_start|>assistant
"""


def run_with_cli(llama_cli: Path, model_path: str, prompt: str, 
                 n_gpu_layers: int = 99, n_predict: int = 512,
                 ctx_size: int = 4096) -> dict:
    """Run inference using llama-cli and parse timing info."""
    
    cmd = [
        str(llama_cli),
        "-m", model_path,
        "-p", prompt,
        "-n", str(n_predict),
        "-c", str(ctx_size),
        "-ngl", str(n_gpu_layers),
        "--no-display-prompt",
        "-v",  # verbose for timing info
    ]
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 min timeout
        )
        
        total_time = time.time() - start_time
        
        # Parse output for timing
        output = result.stderr + result.stdout
        
        # Extract timing info from llama.cpp output
        # Example: "llama_print_timings:        load time =     xxx ms"
        # Example: "llama_print_timings:      sample time =     xxx ms"
        # Example: "llama_print_timings: prompt eval time =     xxx ms /   N tokens"
        # Example: "llama_print_timings:        eval time =     xxx ms /   N tokens"
        
        prefill_ms = 0
        decode_ms = 0
        prompt_tokens = 0
        output_tokens = 0
        prefill_tps = 0
        decode_tps = 0
        
        for line in output.split('\n'):
            if 'prompt eval time' in line:
                # Parse: "prompt eval time =   1234.56 ms /  1000 tokens (  1.23 ms per token,   812.34 tokens per second)"
                try:
                    parts = line.split('=')[1].strip()
                    prefill_ms = float(parts.split('ms')[0].strip())
                    tokens_part = parts.split('/')[1].strip()
                    prompt_tokens = int(tokens_part.split('tokens')[0].strip())
                    if 'tokens per second' in line:
                        tps_part = line.split('tokens per second')[0].split(',')[-1].strip()
                        prefill_tps = float(tps_part)
                except:
                    pass
            elif 'eval time' in line and 'prompt' not in line:
                # Parse: "eval time =    567.89 ms /   100 runs   (  5.68 ms per token,   176.12 tokens per second)"
                try:
                    parts = line.split('=')[1].strip()
                    decode_ms = float(parts.split('ms')[0].strip())
                    runs_part = parts.split('/')[1].strip()
                    output_tokens = int(runs_part.split()[0].strip())
                    if 'tokens per second' in line:
                        tps_part = line.split('tokens per second')[0].split(',')[-1].strip()
                        decode_tps = float(tps_part)
                except:
                    pass
        
        # Get the actual response (without timing info)
        response_lines = []
        capture = False
        for line in result.stdout.split('\n'):
            if not line.startswith('llama_') and not line.startswith('Log '):
                response_lines.append(line)
        response = '\n'.join(response_lines).strip()
        
        return {
            'success': True,
            'prefill_ms': prefill_ms,
            'decode_ms': decode_ms,
            'prompt_tokens': prompt_tokens,
            'output_tokens': output_tokens,
            'prefill_tps': prefill_tps,
            'decode_tps': decode_tps,
            'total_time': total_time,
            'response': response[:200] + '...' if len(response) > 200 else response
        }
        
    except subprocess.TimeoutExpired:
        return {'success': False, 'error': 'Timeout'}
    except Exception as e:
        return {'success': False, 'error': str(e)}


def run_with_server(server_url: str, prompt: str, n_predict: int = 512) -> dict:
    """Run inference using llama.cpp server API."""
    
    if not HAS_REQUESTS:
        return {'success': False, 'error': 'requests library not installed'}
    
    endpoint = f"{server_url.rstrip('/')}/completion"
    
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.7,
        "stop": ["<|im_end|>"],
        "cache_prompt": False,  # Disable cache to measure true prefill
        "timings_per_token": False,  # Reduce output noise
    }
    
    start_time = time.time()
    
    try:
        response = requests.post(endpoint, json=payload, timeout=300)
        total_time = time.time() - start_time
        
        if response.status_code != 200:
            return {'success': False, 'error': f'HTTP {response.status_code}'}
        
        data = response.json()
        
        # Extract timing from server response
        timings = data.get('timings', {})
        
        return {
            'success': True,
            'prefill_ms': timings.get('prompt_ms', 0) or timings.get('prompt_eval_time', 0),
            'decode_ms': timings.get('predicted_ms', 0) or timings.get('eval_time', 0),
            'prompt_tokens': timings.get('prompt_n', 0) or timings.get('prompt_tokens', 0),
            'output_tokens': timings.get('predicted_n', 0) or timings.get('completion_tokens', 0),
            'prefill_tps': timings.get('prompt_per_second', 0),
            'decode_tps': timings.get('predicted_per_second', 0),
            'total_time': total_time,
            'response': data.get('content', '')[:200] + '...'
        }
        
    except requests.Timeout:
        return {'success': False, 'error': 'Timeout'}
    except Exception as e:
        return {'success': False, 'error': str(e)}


def print_header():
    """Print table header."""
    print("\n" + "=" * 120)
    print(f"{'idx':>4} | {'ctx_tok':>8} | {'kv_MB':>8} | {'prefill_ms':>11} | {'decode_ms':>11} | {'out_tok':>8} | {'prefill_t/s':>11} | {'decode_t/s':>11}")
    print("-" * 120)


def print_row(idx: int, ctx_tokens: int, result: dict, model_config: dict):
    """Print a result row."""
    kv_mb = calc_kv_cache_mb(ctx_tokens, model_config)
    if result['success']:
        # Clear line and print (handles interleaved server logs)
        row = f"\r{idx:>4} | {ctx_tokens:>8} | {kv_mb:>8.2f} | {result['prefill_ms']:>11.1f} | {result['decode_ms']:>11.1f} | {result['output_tokens']:>8} | {result['prefill_tps']:>11.1f} | {result['decode_tps']:>11.1f}"
        print(row)
    else:
        print(f"\r{idx:>4} | {ctx_tokens:>8} | {kv_mb:>8.2f} | {'ERROR':>11} | {result.get('error', 'Unknown')[:20]}")


def print_summary(results: list, model_config: dict):
    """Print summary statistics."""
    successful = [r for r in results if r['success']]
    
    if not successful:
        print("\nNo successful runs!")
        return
    
    print("\n" + "=" * 120)
    print("SUMMARY")
    print("-" * 120)
    
    avg_prefill = sum(r['prefill_ms'] for r in successful) / len(successful)
    avg_decode = sum(r['decode_ms'] for r in successful) / len(successful)
    avg_prefill_tps = sum(r['prefill_tps'] for r in successful) / len(successful)
    avg_decode_tps = sum(r['decode_tps'] for r in successful) / len(successful)
    avg_ctx = sum(r['ctx_tokens'] for r in successful) / len(successful)
    avg_out = sum(r['output_tokens'] for r in successful) / len(successful)
    avg_kv_mb = calc_kv_cache_mb(int(avg_ctx), model_config)
    
    print(f"Total samples: {len(results)}, Successful: {len(successful)}")
    print(f"Avg context tokens:  {avg_ctx:.0f}")
    print(f"Avg KV cache size:   {avg_kv_mb:.2f} MB")
    print(f"Avg output tokens:   {avg_out:.0f}")
    print(f"Avg prefill time:    {avg_prefill:.1f} ms ({avg_prefill_tps:.1f} tokens/s)")
    print(f"Avg decode time:     {avg_decode:.1f} ms ({avg_decode_tps:.1f} tokens/s)")
    print(f"Avg total time:      {(avg_prefill + avg_decode):.1f} ms")
    print("=" * 120)


def main():
    parser = argparse.ArgumentParser(description='WCEP 1k-2k Benchmark for llama.cpp')
    parser.add_argument('--model', '-m', type=str, help='Path to GGUF model file')
    parser.add_argument('--server', '-s', type=str, help='llama.cpp server URL (e.g., http://localhost:8080)')
    parser.add_argument('--n-gpu-layers', '-ngl', type=int, default=99, help='Number of GPU layers')
    parser.add_argument('--n-predict', '-n', type=int, default=512, help='Max tokens to generate')
    parser.add_argument('--ctx-size', '-c', type=int, default=4096, help='Context size')
    parser.add_argument('--samples', type=int, default=None, help='Number of samples to run (default: all)')
    parser.add_argument('--output', '-o', type=str, help='Output JSON file for results')
    parser.add_argument('--llama-cli', type=str, help='Path to llama-cli executable')
    parser.add_argument('--model-config', type=str, default='qwen2.5-7b',
                        choices=list(MODEL_CONFIGS.keys()),
                        help=f'Model config for KV cache calculation (default: qwen2.5-7b). Options: {list(MODEL_CONFIGS.keys())}')
    
    args = parser.parse_args()
    
    # Get model config for KV cache calculation
    model_config = MODEL_CONFIGS[args.model_config]
    
    # Validate args
    if not args.model and not args.server:
        print("Error: Either --model or --server must be specified")
        sys.exit(1)
    
    # Find WCEP data
    wcep_path = find_wcep_data()
    if not wcep_path:
        print("Error: WCEP dataset not found!")
        print("Please download from: https://github.com/goodsollee/llamacpp-kvcache")
        sys.exit(1)
    
    print(f"Loading WCEP data from: {wcep_path}")
    with open(wcep_path, 'r') as f:
        wcep_data = json.load(f)
    
    print(f"Loaded {len(wcep_data)} samples")
    
    # Limit samples if specified
    if args.samples:
        wcep_data = wcep_data[:args.samples]
        print(f"Running {len(wcep_data)} samples")
    
    # Setup inference method
    if args.server:
        print(f"Using server mode: {args.server}")
        run_fn = lambda prompt: run_with_server(args.server, prompt, args.n_predict)
    else:
        # Find llama-cli
        llama_cli = Path(args.llama_cli) if args.llama_cli else find_llama_cli()
        if not llama_cli or not llama_cli.exists():
            print("Error: llama-cli not found!")
            print("Please specify --llama-cli or ensure llama-cli is in PATH")
            sys.exit(1)
        
        print(f"Using CLI mode: {llama_cli}")
        print(f"Model: {args.model}")
        print(f"GPU layers: {args.n_gpu_layers}")
        
        run_fn = lambda prompt: run_with_cli(
            llama_cli, args.model, prompt,
            args.n_gpu_layers, args.n_predict, args.ctx_size
        )
    
    # Run benchmark
    print_header()
    
    results = []
    
    try:
        for idx, sample in enumerate(wcep_data):
            context = sample['context']
            ctx_tokens = sample['tokens']
            
            prompt = build_prompt(context)
            result = run_fn(prompt)
            result['ctx_tokens'] = ctx_tokens
            result['cluster'] = sample.get('cluster', f'sample_{idx}')
            
            results.append(result)
            print_row(idx, ctx_tokens, result, model_config)
            
            # Flush output for real-time viewing
            sys.stdout.flush()
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    
    # Print summary
    print_summary(results, model_config)
    
    # Save results if output specified
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")
    
    return results


if __name__ == '__main__':
    main()
