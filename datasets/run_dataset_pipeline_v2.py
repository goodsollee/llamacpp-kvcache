#!/usr/bin/env python3
"""
Dataset Pipeline v2 - Uses llama-server for efficient inference
Instead of loading model for each generation, uses HTTP API with persistent server
"""

import os
import sys
import json
import time
import signal
import argparse
import statistics
import subprocess
import requests
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

# Paths
SCRIPT_DIR = Path(__file__).parent
RAW_DATA_PATH = SCRIPT_DIR / "raw_dataset"
PROCESSED_PATH = SCRIPT_DIR / "processed"
MODELS_DIR = SCRIPT_DIR.parent / "models"

# Model configurations
MODEL_CONFIGS = {
    "qwen2.5_3b": {
        "model_id": "qwen2.5_3b_q8",
        "model_path": str(MODELS_DIR / "qwen2.5-3b-instruct-q8_0.gguf"),
        "n_layer": 36, "n_head_kv": 2, "head_dim": 128,
        "n_ctx": 4096, "gpu_layers": 999,
    },
    "qwen2.5_7b": {
        "model_id": "qwen2.5_7b_q8",
        "model_path": str(MODELS_DIR / "qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf"),
        "n_layer": 28, "n_head_kv": 4, "head_dim": 128,
        "n_ctx": 4096, "gpu_layers": 999,
    },
    "llama3_8b": {
        "model_id": "llama3_8b_q8",
        "model_path": str(MODELS_DIR / "Meta-Llama-3-8B-Instruct.Q8_0.gguf"),
        "n_layer": 32, "n_head_kv": 8, "head_dim": 128,
        "n_ctx": 4096, "gpu_layers": 999,
    },
}

# Calculate KV bytes per token
for name, cfg in MODEL_CONFIGS.items():
    cfg["kv_bytes_per_token"] = cfg["n_layer"] * cfg["n_head_kv"] * cfg["head_dim"] * 2


class LlamaServer:
    """Manages llama-server process and provides API interface"""
    
    def __init__(self, model_config: Dict[str, Any], port: int = 8080, verbose: bool = False):
        self.config = model_config
        self.port = port
        self.verbose = verbose
        self.process = None
        self.base_url = f"http://localhost:{port}"
        self.server_path = "/home/juheon/llama.cpp/build/bin/llama-server"
        
    def start(self) -> bool:
        """Start the llama-server process"""
        if self.process:
            self.stop()
        
        cmd = [
            self.server_path,
            "-m", self.config["model_path"],
            "--port", str(self.port),
            "-ngl", str(self.config["gpu_layers"]),
            "-c", str(self.config["n_ctx"]),
            "--parallel", "1",  # Single slot for consistent timing
        ]
        
        print(f"Starting llama-server on port {self.port}...")
        if self.verbose:
            print(f"Command: {' '.join(cmd)}")
        
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE if not self.verbose else None,
            stderr=subprocess.PIPE if not self.verbose else None,
        )
        
        # Wait for server to be ready
        max_wait = 120  # 2 minutes max
        start_time = time.time()
        while time.time() - start_time < max_wait:
            try:
                response = requests.get(f"{self.base_url}/health", timeout=2)
                if response.status_code == 200:
                    print(f"Server ready in {time.time() - start_time:.1f}s")
                    return True
            except:
                pass
            time.sleep(1)
        
        print("Server failed to start!")
        self.stop()
        return False
    
    def stop(self):
        """Stop the llama-server process"""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except:
                self.process.kill()
            self.process = None
            print("Server stopped")
    
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7, 
                 seed: int = -1) -> Tuple[str, int, float]:
        """Generate text using the server API"""
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "seed": seed if seed > 0 else int(time.time() * 1000) % 100000,
            "stream": False,
        }
        
        start_time = time.time()
        try:
            response = requests.post(
                f"{self.base_url}/completion",
                json=payload,
                timeout=300
            )
            elapsed_ms = (time.time() - start_time) * 1000
            
            if response.status_code == 200:
                result = response.json()
                content = result.get("content", "")
                # Use actual token count from server response
                tokens_predicted = result.get("tokens_predicted", len(content) // 4)
                return content, tokens_predicted, elapsed_ms
            else:
                if self.verbose:
                    print(f"Error: {response.status_code} - {response.text}")
                return "", 0, elapsed_ms
        except Exception as e:
            if self.verbose:
                print(f"Exception: {e}")
            return "", 0, (time.time() - start_time) * 1000
    
    def tokenize(self, text: str) -> int:
        """Get token count using server API"""
        try:
            response = requests.post(
                f"{self.base_url}/tokenize",
                json={"content": text},
                timeout=30
            )
            if response.status_code == 200:
                return len(response.json().get("tokens", []))
        except:
            pass
        return len(text) // 4  # Fallback


class MultiDoc2DialAdapter:
    def __init__(self, raw_data_path: Path, min_tokens: int = 1000, max_tokens: int = 2000):
        self.raw_data_path = raw_data_path
        self.min_tokens, self.max_tokens = min_tokens, max_tokens
    
    def load_contexts(self, num_sets: int = 5, contexts_per_set: int = 20) -> List[List[Dict[str, Any]]]:
        doc_path = self.raw_data_path / "multidoc2dial" / "data" / "multidoc2dial" / "multidoc2dial_doc.json"
        with open(doc_path) as f:
            data = json.load(f)
        
        all_contexts = []
        for domain, domain_data in data.get('doc_data', {}).items():
            for doc_id, doc_info in domain_data.items():
                spans = doc_info.get('spans', {})
                combined_text = " ".join([s.get('text_sp', '') for s in spans.values()])
                token_count = len(combined_text) // 4
                if self.min_tokens <= token_count <= self.max_tokens:
                    all_contexts.append({
                        'id': f"{domain}_{doc_id}",
                        'content': combined_text,
                        'estimated_tokens': token_count,
                        'domain': domain,
                        'doc_id': doc_id,
                    })
        
        all_contexts.sort(key=lambda x: x['estimated_tokens'])
        sets = []
        for i in range(num_sets):
            start_idx = i * contexts_per_set
            end_idx = start_idx + contexts_per_set
            if end_idx <= len(all_contexts):
                sets.append(all_contexts[start_idx:end_idx])
        return sets
    
    def get_actual_query(self) -> str:
        return "Summarize it."
    
    def get_dataset_name(self) -> str:
        return "multidoc2dial"


class WCEPAdapter:
    def __init__(self, raw_data_path: Path, min_tokens: int = 500, max_tokens: int = 1500):
        self.raw_data_path = raw_data_path
        self.min_tokens, self.max_tokens = min_tokens, max_tokens
    
    def load_contexts(self, num_sets: int = 5, contexts_per_set: int = 20) -> List[List[Dict[str, Any]]]:
        wcep_path = self.raw_data_path / "wcep-mds-dataset" / "data" / "wcp-mds-dataset" / "val.jsonl"
        samples = [json.loads(line) for line in open(wcep_path)]
        
        all_contexts = []
        for idx, sample in enumerate(samples):
            combined_text = ""
            # Use only first 5 articles to keep context size reasonable
            for i, article in enumerate(sample.get('articles', [])[:5]):
                combined_text += f"\n\n=== Article {i+1} ===\n{article.get('text', '')}"
            
            token_count = len(combined_text) // 4
            if self.min_tokens <= token_count <= self.max_tokens:
                all_contexts.append({
                    'id': f"wcep_{idx:04d}",
                    'content': combined_text,
                    'estimated_tokens': token_count,
                    'summary': sample.get('summary', ''),
                })
        
        all_contexts.sort(key=lambda x: x['estimated_tokens'])
        sets = []
        for i in range(num_sets):
            start_idx = i * contexts_per_set
            end_idx = start_idx + contexts_per_set
            if end_idx <= len(all_contexts):
                sets.append(all_contexts[start_idx:end_idx])
        return sets
    
    def get_actual_query(self) -> str:
        return "Summarize it."
    
    def get_dataset_name(self) -> str:
        return "wcep"


class MuSiQueAdapter:
    """MuSiQue: Multi-hop QA dataset"""
    def __init__(self, raw_data_path: Path, min_tokens: int = 1000, max_tokens: int = 2000):
        self.raw_data_path = raw_data_path
        self.min_tokens, self.max_tokens = min_tokens, max_tokens
    
    def load_contexts(self, num_sets: int = 5, contexts_per_set: int = 20) -> List[List[Dict[str, Any]]]:
        musique_path = self.raw_data_path / "musique" / "data" / "musique_full_v1.0_dev.jsonl"
        samples = [json.loads(line) for line in open(musique_path)]
        
        all_contexts = []
        for idx, sample in enumerate(samples):
            # Combine all paragraphs as context
            paragraphs = sample.get('paragraphs', [])
            combined_text = ""
            for p in paragraphs:
                combined_text += f"\n\n=== {p.get('title', 'Paragraph')} ===\n{p.get('paragraph_text', '')}"
            
            token_count = len(combined_text) // 4
            question = sample.get('question', '')
            
            if self.min_tokens <= token_count <= self.max_tokens:
                all_contexts.append({
                    'id': f"musique_{idx:04d}",
                    'content': combined_text,
                    'estimated_tokens': token_count,
                    'question': question,
                    'answer': sample.get('answer', ''),
                })
        
        all_contexts.sort(key=lambda x: x['estimated_tokens'])
        sets = []
        for i in range(num_sets):
            start_idx = i * contexts_per_set
            end_idx = start_idx + contexts_per_set
            if end_idx <= len(all_contexts):
                sets.append(all_contexts[start_idx:end_idx])
        return sets
    
    def get_actual_query(self) -> str:
        return "Summarize it."
    
    def get_dataset_name(self) -> str:
        return "musique"


def process_context(server: LlamaServer, context: Dict[str, Any], adapter, 
                    outputs_dir: Path, num_repeats: int, model_config: Dict,
                    verbose: bool = False) -> Dict[str, Any]:
    """Process a single context with prediction and repeated generation"""
    
    context_id = context['id']
    content = context['content']
    
    # Get actual token count
    prompt_tokens = server.tokenize(content)
    kvcache_size = prompt_tokens * model_config["kv_bytes_per_token"]
    
    # Get actual query
    actual_query = adapter.get_actual_query()
    full_prompt = f"{content}\n\n{actual_query}"
    
    # Prediction query - show the actual query and ask for token estimate
    pred_prompt = f"{content}\n\nQuestion: {actual_query}\n\nBefore responding, estimate how many tokens your response will contain. Reply with just a number."
    pred_output, _, _ = server.generate(pred_prompt, max_tokens=50, temperature=0.0)
    try:
        predicted_tokens = int(''.join(filter(str.isdigit, pred_output.split()[0] if pred_output.split() else '0')))
    except:
        predicted_tokens = 0
    
    # Actual generation (repeats)
    actual_tokens_list = []
    inference_times_list = []
    
    for i in range(num_repeats):
        output, token_count, inference_time = server.generate(
            full_prompt, max_tokens=1024, temperature=0.7
        )
        actual_tokens_list.append(token_count)
        inference_times_list.append(inference_time)
        
        if verbose and (i + 1) % 10 == 0:
            print(f"    Repeat {i+1}/{num_repeats}: {token_count} tokens, {inference_time:.0f}ms")
        
        # Save first output
        if i == 0:
            with open(outputs_dir / f"{context_id}.txt", 'w') as f:
                f.write(output)
    
    # Calculate statistics
    actual_mean = statistics.mean(actual_tokens_list) if actual_tokens_list else 0
    actual_std = statistics.stdev(actual_tokens_list) if len(actual_tokens_list) > 1 else 0
    
    if actual_mean > 0:
        error_mean_pct = ((predicted_tokens - actual_mean) / actual_mean) * 100
        errors = [(predicted_tokens - a) / a * 100 for a in actual_tokens_list if a > 0]
        error_std_pct = statistics.stdev(errors) if len(errors) > 1 else 0
    else:
        error_mean_pct, error_std_pct = 0, 0
    
    return {
        'context_id': context_id,
        'context_tokens': prompt_tokens,
        'kvcache_size_bytes': kvcache_size,
        'predicted_tokens': predicted_tokens,
        'actual_mean': round(actual_mean, 2),
        'actual_std': round(actual_std, 2),
        'error_mean_pct': round(error_mean_pct, 2),
        'error_std_pct': round(error_std_pct, 2),
        'inference_time_mean_ms': round(statistics.mean(inference_times_list) if inference_times_list else 0, 2),
        'inference_time_std_ms': round(statistics.stdev(inference_times_list) if len(inference_times_list) > 1 else 0, 2),
    }


def process_dataset(model_name: str, dataset_name: str, sets_to_process: List[int],
                    num_repeats: int, verbose: bool = False):
    """Process a dataset with a specific model"""
    
    model_config = MODEL_CONFIGS[model_name]
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Sets: {sets_to_process}")
    print(f"Repeats: {num_repeats}")
    print(f"{'='*60}\n")
    
    # Create output directory
    output_base = PROCESSED_PATH / model_config["model_id"] / dataset_name
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Save model info
    with open(output_base.parent / "model_info.json", 'w') as f:
        json.dump({k: v for k, v in model_config.items() if k != "model_path"}, f, indent=2)
    
    # Load adapter
    if dataset_name == "multidoc2dial":
        adapter = MultiDoc2DialAdapter(RAW_DATA_PATH)
    elif dataset_name == "wcep":
        adapter = WCEPAdapter(RAW_DATA_PATH)
    elif dataset_name == "musique":
        adapter = MuSiQueAdapter(RAW_DATA_PATH)
    else:
        print(f"Unknown dataset: {dataset_name}")
        return
    
    print(f"Loading {dataset_name} contexts...")
    all_sets = adapter.load_contexts(num_sets=max(sets_to_process) + 1, contexts_per_set=20)
    
    # Start server
    server = LlamaServer(model_config, port=8080, verbose=verbose)
    if not server.start():
        print("Failed to start server!")
        return
    
    try:
        all_set_stats = []
        
        for set_idx in sets_to_process:
            if set_idx >= len(all_sets):
                print(f"Set {set_idx} not available")
                continue
            
            contexts = all_sets[set_idx]
            set_dir = output_base / f"set_{set_idx:02d}"
            set_dir.mkdir(parents=True, exist_ok=True)
            (set_dir / "outputs").mkdir(exist_ok=True)
            (set_dir / "traffic_configs").mkdir(exist_ok=True)
            
            print(f"\n=== Processing Set {set_idx} ({len(contexts)} contexts) ===")
            
            set_results = []
            for ctx_idx, context in enumerate(contexts):
                print(f"  Context {ctx_idx+1}/{len(contexts)}: {context['id']}")
                
                result = process_context(
                    server, context, adapter,
                    set_dir / "outputs", num_repeats, model_config, verbose
                )
                set_results.append(result)
                
                print(f"    Predicted: {result['predicted_tokens']}, "
                      f"Actual: {result['actual_mean']:.1f} +/- {result['actual_std']:.1f}")
                print(f"    Error: {result['error_mean_pct']:.1f}% +/- {result['error_std_pct']:.1f}%")
                
                # Save traffic config
                traffic_dir = set_dir / "traffic_configs" / result['context_id']
                traffic_dir.mkdir(parents=True, exist_ok=True)
                with open(traffic_dir / "metadata.json", 'w') as f:
                    json.dump(result, f, indent=2)
            
            # Save set stats
            with open(set_dir / "decoding_stats.csv", 'w') as f:
                headers = list(set_results[0].keys())
                f.write(','.join(headers) + '\n')
                for r in set_results:
                    f.write(','.join(str(r[h]) for h in headers) + '\n')
            
            # Calculate set summary
            set_summary = {
                'set_id': f"set_{set_idx:02d}",
                'num_contexts': len(set_results),
                'avg_context_tokens': round(statistics.mean([r['context_tokens'] for r in set_results]), 1),
                'avg_predicted': round(statistics.mean([r['predicted_tokens'] for r in set_results]), 1),
                'avg_actual_mean': round(statistics.mean([r['actual_mean'] for r in set_results]), 1),
                'avg_error_mean_pct': round(statistics.mean([r['error_mean_pct'] for r in set_results]), 2),
                'avg_error_std_pct': round(statistics.mean([r['error_std_pct'] for r in set_results]), 2),
            }
            all_set_stats.append(set_summary)
            print(f"\n  Set {set_idx} Summary: Error {set_summary['avg_error_mean_pct']:.2f}% +/- {set_summary['avg_error_std_pct']:.2f}%")
        
        # Save overall summary
        if all_set_stats:
            with open(output_base / "summary.csv", 'w') as f:
                headers = list(all_set_stats[0].keys())
                f.write(','.join(headers) + '\n')
                for s in all_set_stats:
                    f.write(','.join(str(s[h]) for h in headers) + '\n')
                
                # Total row
                total = {
                    'set_id': 'total',
                    'num_contexts': sum(s['num_contexts'] for s in all_set_stats),
                    'avg_context_tokens': round(statistics.mean([s['avg_context_tokens'] for s in all_set_stats]), 1),
                    'avg_predicted': round(statistics.mean([s['avg_predicted'] for s in all_set_stats]), 1),
                    'avg_actual_mean': round(statistics.mean([s['avg_actual_mean'] for s in all_set_stats]), 1),
                    'avg_error_mean_pct': round(statistics.mean([s['avg_error_mean_pct'] for s in all_set_stats]), 2),
                    'avg_error_std_pct': round(statistics.mean([s['avg_error_std_pct'] for s in all_set_stats]), 2),
                }
                f.write(','.join(str(total[h]) for h in headers) + '\n')
        
        print(f"\n Done: {output_base}")
        
    finally:
        server.stop()


def main():
    parser = argparse.ArgumentParser(description='Dataset Pipeline v2 - Server Mode')
    parser.add_argument('--model', type=str, default='all',
                        help='qwen2.5_3b, qwen2.5_7b, llama3_8b, or all')
    parser.add_argument('--dataset', type=str, default='all',
                        help='multidoc2dial, wcep, or all')
    parser.add_argument('--sets', type=str, default='0,1,2,3,4',
                        help='Comma-separated set indices')
    parser.add_argument('--repeats', type=int, default=100,
                        help='Number of generation repeats per context')
    parser.add_argument('--verbose', action='store_true',
                        help='Verbose output')
    args = parser.parse_args()
    
    models = list(MODEL_CONFIGS.keys()) if args.model == 'all' else [args.model]
    datasets = ['wcep', 'musique'] if args.dataset == 'all' else [args.dataset]
    sets_to_process = [int(x) for x in args.sets.split(',')]
    
    for model in models:
        if model not in MODEL_CONFIGS:
            print(f"Unknown model: {model}")
            continue
        
        for dataset in datasets:
            try:
                process_dataset(model, dataset, sets_to_process, args.repeats, args.verbose)
            except Exception as e:
                print(f"Error processing {model}/{dataset}: {e}")
                import traceback
                traceback.print_exc()
    
    print("\n All processing complete!")


if __name__ == "__main__":
    main()
