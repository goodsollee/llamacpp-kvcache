#!/usr/bin/env python3
"""
Dataset Pipeline for KV Cache Experiments

This script processes datasets (MultiDoc2Dial, WCEP) to:
1. (Optional) Generate KV caches for each context
2. Run prediction queries to estimate decoding length
3. Run actual generation (N repeats) to measure actual decoding length
4. Calculate error statistics (mean, std in %)
5. Generate traffic configs for automated experiments

Usage:
    # Without KV cache generation (default)
    python3 run_dataset_pipeline.py --model qwen2.5_3b --dataset multidoc2dial --sets 0,1,2,3,4 --repeats 100
    
    # With KV cache generation
    python3 run_dataset_pipeline.py --model qwen2.5_7b --dataset all --repeats 100 --generate-kvcache
    
    # All models and datasets
    python3 run_dataset_pipeline.py --model all --dataset all --repeats 100
"""

import os
import sys
import json
import csv
import argparse
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import statistics

SCRIPT_DIR = Path(__file__).parent.absolute()
LLAMACPP_DIR = SCRIPT_DIR.parent
WEBRTC_SRC = LLAMACPP_DIR.parent.parent

MODEL_CONFIGS = {
    "qwen2.5_3b": {
        "model_id": "qwen2.5_3b_q8",
        "model_path": str(LLAMACPP_DIR / "models" / "qwen2.5-3b-instruct-q8_0.gguf"),
        "model_quantization": "Q8_0",
        "kv_cache_type": "Q8_0",
        "n_layer": 36, "n_head": 16, "n_head_kv": 2, "head_dim": 128,
        "gpu_layers": 999, "n_ctx": 4096,
    },
    "qwen2.5_7b": {
        "model_id": "qwen2.5_7b_q8",
        "model_path": str(LLAMACPP_DIR / "models" / "qwen2.5-7b-instruct-q8_0-00001-of-00003.gguf"),
        "model_quantization": "Q8_0",
        "kv_cache_type": "Q8_0",
        "n_layer": 28, "n_head": 28, "n_head_kv": 4, "head_dim": 128,
        "gpu_layers": 999, "n_ctx": 4096,
    },
    "llama3_8b": {
        "model_id": "llama3_8b_q8",
        "model_path": str(LLAMACPP_DIR / "models" / "Meta-Llama-3-8B-Instruct.Q8_0.gguf"),
        "model_quantization": "Q8_0",
        "kv_cache_type": "Q8_0",
        "n_layer": 32, "n_head": 32, "n_head_kv": 8, "head_dim": 128,
        "gpu_layers": 999, "n_ctx": 4096,
    },
}

for model_name, config in MODEL_CONFIGS.items():
    config["kv_bytes_per_token"] = config["n_layer"] * config["n_head_kv"] * config["head_dim"] * 2 * 1


class LLMInterface:
    def __init__(self, model_config: Dict[str, Any], verbose: bool = False):
        self.config = model_config
        self.verbose = verbose
        self.llm_cli_path = str(Path("/home/juheon/llama.cpp/build/bin/llama-cli"))
        if not os.path.exists(self.llm_cli_path):
            self.llm_cli_path = str(LLAMACPP_DIR / "llama.cpp" / "llama-cli")
            if not os.path.exists(self.llm_cli_path):
                raise FileNotFoundError(f"llama-cli not found")
    
    def count_tokens(self, text: str) -> int:
        return len(text) // 4
    
    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> Tuple[str, int, float]:
        cmd = [self.llm_cli_path, "-m", self.config["model_path"], "-p", prompt,
               "-n", str(max_tokens), "--temp", str(temperature),
               "-ngl", str(self.config["gpu_layers"]), "-c", str(self.config["n_ctx"]),
               "--no-display-prompt", "-s", str(int(time.time() * 1000) % 100000)]
        start_time = time.time()
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            elapsed_ms = (time.time() - start_time) * 1000
            if result.returncode != 0:
                if self.verbose: print(f"Error: {result.stderr}")
                return "", 0, elapsed_ms
            output = result.stdout.strip()
            return output, self.count_tokens(output), elapsed_ms
        except subprocess.TimeoutExpired:
            return "", 0, 300000
        except Exception as e:
            if self.verbose: print(f"Exception: {e}")
            return "", 0, 0
    
    def generate_kvcache(self, prompt: str, output_path: str) -> Tuple[bool, int]:
        llm_engine_path = str(WEBRTC_SRC / "out" / "Release" / "llm_engine_cli")
        if os.path.exists(llm_engine_path):
            cmd = [llm_engine_path, "--model", self.config["model_path"], "--prompt", prompt,
                   "--save-kvcache", output_path, "--gpu-layers", str(self.config["gpu_layers"]),
                   "--ctx-size", str(self.config["n_ctx"])]
        else:
            cmd = [self.llm_cli_path, "-m", self.config["model_path"], "-p", prompt,
                   "-n", "1", "-ngl", str(self.config["gpu_layers"]), "-c", str(self.config["n_ctx"]),
                   "--prompt-cache", output_path]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                if self.verbose: print(f"KV cache failed: {result.stderr}")
                return False, 0
            return True, self.count_tokens(prompt)
        except Exception as e:
            if self.verbose: print(f"Exception: {e}")
            return False, 0


class DatasetAdapter(ABC):
    @abstractmethod
    def load_contexts(self, num_sets: int, contexts_per_set: int) -> List[List[Dict[str, Any]]]: pass
    @abstractmethod
    def get_prediction_query(self) -> str: pass
    @abstractmethod
    def get_actual_query(self) -> str: pass
    @abstractmethod
    def get_dataset_name(self) -> str: pass


class MultiDoc2DialAdapter(DatasetAdapter):
    def __init__(self, raw_data_path: str, min_tokens: int = 1000, max_tokens: int = 2000):
        self.raw_data_path = Path(raw_data_path)
        self.min_tokens, self.max_tokens = min_tokens, max_tokens
    
    def load_contexts(self, num_sets: int = 5, contexts_per_set: int = 20) -> List[List[Dict[str, Any]]]:
        doc_path = self.raw_data_path / "multidoc2dial" / "data" / "multidoc2dial" / "multidoc2dial_doc.json"
        with open(doc_path, 'r') as f: data = json.load(f)
        all_docs = []
        for domain, domain_data in data.get('doc_data', {}).items():
            for doc_id, doc_data in domain_data.items():
                content = doc_data.get('doc_text', '')
                token_count = len(content) // 4
                if self.min_tokens <= token_count <= self.max_tokens:
                    all_docs.append({'id': f"{domain}_{doc_id}", 'domain': domain, 'content': content, 'token_count': token_count})
        all_docs.sort(key=lambda x: x['token_count'])
        selected = all_docs[:num_sets * contexts_per_set]
        return [[selected[i*contexts_per_set+j] for j in range(contexts_per_set) if i*contexts_per_set+j < len(selected)] for i in range(num_sets)]
    
    def get_prediction_query(self) -> str:
        return "You will analyze the document above for conflicts. Estimate how many tokens you need. Answer with just a number."
    def get_actual_query(self) -> str:
        return "Review these clauses. Identify any conflicts, inconsistencies, or overlapping definitions. Provide detailed analysis."
    def get_dataset_name(self) -> str: return "multidoc2dial"


class WCEPAdapter(DatasetAdapter):
    def __init__(self, raw_data_path: str, min_tokens: int = 1000, max_tokens: int = 2000):
        self.raw_data_path = Path(raw_data_path)
        self.min_tokens, self.max_tokens = min_tokens, max_tokens
    
    def load_contexts(self, num_sets: int = 5, contexts_per_set: int = 20) -> List[List[Dict[str, Any]]]:
        wcep_path = self.raw_data_path / "wcep-mds-dataset" / "data" / "wcp-mds-dataset" / "val.jsonl"
        samples = [json.loads(line) for line in open(wcep_path)]
        all_contexts = []
        for sample in samples:
            combined_text, article_count = "", 0
            for article in sample.get('articles', []):
                combined_text += f"\n\n=== Article {article_count + 1} ===\n{article.get('text', '')}"
                article_count += 1
                if len(combined_text) // 4 >= self.min_tokens: break
            token_count = len(combined_text) // 4
            if self.min_tokens <= token_count <= self.max_tokens:
                all_contexts.append({'id': sample.get('id', str(len(all_contexts))), 'content': combined_text.strip(),
                                     'token_count': token_count, 'num_articles': article_count})
        selected = all_contexts[:num_sets * contexts_per_set]
        return [[selected[i*contexts_per_set+j] for j in range(contexts_per_set) if i*contexts_per_set+j < len(selected)] for i in range(num_sets)]
    
    def get_prediction_query(self) -> str:
        return "You will summarize the articles above. Estimate how many tokens you need. Answer with just a number."
    def get_actual_query(self) -> str:
        return "Summarize the following articles concisely, capturing key events and their significance."
    def get_dataset_name(self) -> str: return "wcep"


def process_context(llm, context, context_idx, output_dir, prediction_query, actual_query,
                   num_repeats=100, generate_kvcache=False, model_config=None, verbose=False):
    context_id = f"ctx_{context_idx:03d}"
    outputs_dir = output_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    content = context['content']
    prompt_tokens = context.get('token_count', 0)
    
    # KV cache (optional)
    if generate_kvcache:
        kvcache_dir = output_dir / "kvcache"
        kvcache_dir.mkdir(parents=True, exist_ok=True)
        kvcache_path = kvcache_dir / f"{context_id}.bin"
        success, prompt_tokens = llm.generate_kvcache(content, str(kvcache_path))
        kvcache_size = kvcache_path.stat().st_size if kvcache_path.exists() else 0
    else:
        kvcache_size = prompt_tokens * model_config.get('kv_bytes_per_token', 0) if model_config else 0
    
    # Prediction query
    pred_output, _, _ = llm.generate(f"{content}\n\n{prediction_query}", max_tokens=50, temperature=0.0)
    try: predicted_tokens = int(''.join(filter(str.isdigit, pred_output.split()[0] if pred_output.split() else '0')))
    except: predicted_tokens = 0
    
    # Actual generation (repeats)
    actual_tokens_list, inference_times_list = [], []
    full_prompt = f"{content}\n\n{actual_query}"
    for i in range(num_repeats):
        output, token_count, inference_time = llm.generate(full_prompt, max_tokens=512, temperature=0.7)
        actual_tokens_list.append(token_count)
        inference_times_list.append(inference_time)
        if verbose and (i + 1) % 10 == 0: print(f"    Repeat {i+1}/{num_repeats}: {token_count} tokens")
        if i == 0:
            with open(outputs_dir / f"{context_id}.txt", 'w') as f: f.write(output)
    
    actual_mean = statistics.mean(actual_tokens_list) if actual_tokens_list else 0
    actual_std = statistics.stdev(actual_tokens_list) if len(actual_tokens_list) > 1 else 0
    if actual_mean > 0:
        error_mean_pct = ((predicted_tokens - actual_mean) / actual_mean) * 100
        errors = [(predicted_tokens - a) / a * 100 for a in actual_tokens_list if a > 0]
        error_std_pct = statistics.stdev(errors) if len(errors) > 1 else 0
    else:
        error_mean_pct, error_std_pct = 0, 0
    
    return {'context_id': context_id, 'context_tokens': prompt_tokens, 'kvcache_size_bytes': kvcache_size,
            'predicted_tokens': predicted_tokens, 'actual_mean': round(actual_mean, 2), 'actual_std': round(actual_std, 2),
            'error_mean_pct': round(error_mean_pct, 2), 'error_std_pct': round(error_std_pct, 2),
            'inference_time_mean_ms': round(statistics.mean(inference_times_list) if inference_times_list else 0, 2),
            'inference_time_std_ms': round(statistics.stdev(inference_times_list) if len(inference_times_list) > 1 else 0, 2)}


def generate_traffic_config(context_stats, output_dir, model_config):
    context_id = context_stats['context_id']
    traffic_dir = output_dir / "traffic_configs" / context_id
    traffic_dir.mkdir(parents=True, exist_ok=True)
    
    with open(traffic_dir / "metadata.json", 'w') as f:
        json.dump({'context_id': context_id, 'context_tokens': context_stats['context_tokens'],
                   'kvcache_size_bytes': context_stats['kvcache_size_bytes'],
                   'predicted_decoding_tokens': context_stats['predicted_tokens'],
                   'actual_decoding_mean': context_stats['actual_mean'],
                   'model_id': model_config['model_id'], 'kv_bytes_per_token': model_config['kv_bytes_per_token']}, f, indent=2)
    
    decoding_tokens = int(context_stats['actual_mean'])
    with open(traffic_dir / "hafs_sequence.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_ms', 'action', 'data_bytes'])
        writer.writerow([0, 'send_kvcache', context_stats['kvcache_size_bytes']])
        for i in range(decoding_tokens):
            writer.writerow([(i + 1) * 20, 'decode_token', 4])
    
    with open(traffic_dir / "rtp.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time_ms', 'packet_size', 'packet_type'])
        kv_size = context_stats['kvcache_size_bytes']
        for i in range((kv_size + 1199) // 1200):
            writer.writerow([i, min(1200, kv_size - i * 1200), 'kvcache'])


def process_set(llm, adapter, set_idx, contexts, output_dir, model_config, num_repeats=100, generate_kvcache=False, verbose=False):
    set_dir = output_dir / f"set_{set_idx:02d}"
    set_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Processing Set {set_idx:02d} ({len(contexts)} contexts) ===")
    
    all_stats = []
    for i, context in enumerate(contexts):
        print(f"  Context {i+1}/{len(contexts)}: {context.get('id', f'ctx_{i}')}")
        stats = process_context(llm, context, i, set_dir, adapter.get_prediction_query(), adapter.get_actual_query(),
                               num_repeats, generate_kvcache, model_config, verbose)
        all_stats.append(stats)
        generate_traffic_config(stats, set_dir, model_config)
        print(f"    Predicted: {stats['predicted_tokens']}, Actual: {stats['actual_mean']:.1f} +/- {stats['actual_std']:.1f}")
        print(f"    Error: {stats['error_mean_pct']:.1f}% +/- {stats['error_std_pct']:.1f}%")
    
    with open(set_dir / "decoding_stats.csv", 'w', newline='') as f:
        if all_stats:
            writer = csv.DictWriter(f, fieldnames=all_stats[0].keys())
            writer.writeheader()
            writer.writerows(all_stats)
    
    with open(set_dir / "benchmark.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['name', 'ha_algorithm', 'ma_algorithm', 'scheduler', 'compute_profile', 'llm_profile',
                        'trace_config', 'traffic_config', 'warmup_s', 'duration_s', 'mode', 'llm_sync', 'llm_profile_name'])
        for stat in all_stats:
            writer.writerow([f"{adapter.get_dataset_name()}_{stat['context_id']}", 'agentrtc', 'hafs', 'snf', '', 
                            'h100_qwen7b_kvcache', 'config/traces/ethernet', f"traffic_configs/{stat['context_id']}",
                            '30', '60', 'emulation', 'yes', model_config['model_id']])
    
    if all_stats:
        return {'set_id': f"set_{set_idx:02d}", 'num_contexts': len(all_stats),
                'avg_context_tokens': round(statistics.mean([s['context_tokens'] for s in all_stats]), 1),
                'avg_predicted': round(statistics.mean([s['predicted_tokens'] for s in all_stats]), 1),
                'avg_actual_mean': round(statistics.mean([s['actual_mean'] for s in all_stats]), 1),
                'avg_error_mean_pct': round(statistics.mean([s['error_mean_pct'] for s in all_stats]), 2),
                'avg_error_std_pct': round(statistics.mean([s['error_std_pct'] for s in all_stats]), 2)}
    return {}


def process_dataset(model_name, dataset_name, sets_to_process, num_repeats=100, generate_kvcache=False, verbose=False):
    model_config = MODEL_CONFIGS[model_name]
    print(f"\n{'='*60}\nModel: {model_name}\nDataset: {dataset_name}\nSets: {sets_to_process}")
    print(f"Repeats: {num_repeats}\nGenerate KV Cache: {generate_kvcache}\n{'='*60}")
    
    llm = LLMInterface(model_config, verbose)
    raw_data_path = SCRIPT_DIR / "raw_dataset"
    adapter = MultiDoc2DialAdapter(str(raw_data_path)) if dataset_name == "multidoc2dial" else WCEPAdapter(str(raw_data_path))
    
    print(f"\nLoading {dataset_name} contexts...")
    all_sets = adapter.load_contexts(num_sets=max(sets_to_process) + 1, contexts_per_set=20)
    
    output_base = SCRIPT_DIR / "processed" / model_config['model_id'] / dataset_name
    output_base.mkdir(parents=True, exist_ok=True)
    
    with open(output_base.parent / "model_info.json", 'w') as f:
        json.dump({**model_config, 'created_at': datetime.now().isoformat(), 'generate_kvcache': generate_kvcache}, f, indent=2)
    
    set_summaries = [process_set(llm, adapter, idx, all_sets[idx], output_base, model_config, num_repeats, generate_kvcache, verbose)
                     for idx in sets_to_process if idx < len(all_sets)]
    
    if set_summaries:
        with open(output_base / "summary.csv", 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=set_summaries[0].keys())
            writer.writeheader()
            writer.writerows(set_summaries)
            writer.writerow({'set_id': 'total', 'num_contexts': sum(s['num_contexts'] for s in set_summaries),
                            'avg_context_tokens': round(statistics.mean([s['avg_context_tokens'] for s in set_summaries]), 1),
                            'avg_predicted': round(statistics.mean([s['avg_predicted'] for s in set_summaries]), 1),
                            'avg_actual_mean': round(statistics.mean([s['avg_actual_mean'] for s in set_summaries]), 1),
                            'avg_error_mean_pct': round(statistics.mean([s['avg_error_mean_pct'] for s in set_summaries]), 2),
                            'avg_error_std_pct': round(statistics.mean([s['avg_error_std_pct'] for s in set_summaries]), 2)})
    print(f"\n Done: {output_base}")


def main():
    parser = argparse.ArgumentParser(description='Dataset Pipeline for KV Cache Experiments')
    parser.add_argument('--model', type=str, default='all', help='qwen2.5_3b, qwen2.5_7b, llama3_8b, or all')
    parser.add_argument('--dataset', type=str, default='all', help='multidoc2dial, wcep, or all')
    parser.add_argument('--sets', type=str, default='0,1,2,3,4', help='Comma-separated set indices')
    parser.add_argument('--repeats', type=int, default=100, help='Number of generation repeats')
    parser.add_argument('--generate-kvcache', action='store_true', help='Generate KV cache files')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    args = parser.parse_args()
    
    sets_to_process = [int(s.strip()) for s in args.sets.split(',')]
    models = list(MODEL_CONFIGS.keys()) if args.model == 'all' else [args.model]
    datasets = ['multidoc2dial', 'wcep'] if args.dataset == 'all' else [args.dataset]
    
    for model in models:
        if model not in MODEL_CONFIGS:
            print(f"Unknown model: {model}")
            continue
        for dataset in datasets:
            process_dataset(model, dataset, sets_to_process, args.repeats, args.generate_kvcache, args.verbose)
    
    print("\n All processing complete!")


if __name__ == "__main__":
    main()
