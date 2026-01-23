#!/usr/bin/env python3
"""
Unified Prediction Benchmark - Compare HuggingFace vs llama.cpp
Uses the same wcep_experiment/sets context sets for fair comparison.

Both use one-shot prediction+generation (predict length first, then generate).
"""

import json
import time
import argparse
import statistics
import requests
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re

# Configuration
SCRIPT_DIR = Path(__file__).parent
CONTEXT_SETS_DIR = SCRIPT_DIR / "wcep_experiment" / "sets"
OUTPUT_DIR = SCRIPT_DIR / "benchmark_results"

# llama-server settings
LLAMA_SERVER_URL = "http://localhost:8080"


def load_context_set(set_id: int) -> Dict:
    """Load a context set from JSON file"""
    set_path = CONTEXT_SETS_DIR / f"set_{set_id:02d}.json"
    with open(set_path) as f:
        return json.load(f)


class HuggingFaceBenchmark:
    """Benchmark using HuggingFace transformers (one-shot prediction+generation)"""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", quantization: str = "bf16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[HuggingFace] Loading {model_name} ({quantization})...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if quantization == '8bit':
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, load_in_8bit=True, device_map="auto"
            )
        elif quantization == '16bit':
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float16, device_map=self.device
            )
        else:  # bf16
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.bfloat16, device_map=self.device
            )
        
        self.model.eval()
        self.torch = torch
        print("[HuggingFace] Model loaded")
    
    def generate_with_prediction(self, context: str, query: str, max_tokens: int = 512) -> Dict:
        """One-shot: predict length + generate in single inference"""
        
        # Prompt that asks for prediction first, then actual response
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"""Based on the following document:

{context}

Request: {query}

Before generating the response, first output a single number indicating the predicted length of your response (number of tokens), then provide the actual response."""}
        ]
        
        input_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = self.tokenizer(input_text, return_tensors="pt").to(self.device)
        prompt_tokens = input_ids.input_ids.shape[1]
        
        start_time = time.time()
        
        with self.torch.no_grad():
            output = self.model.generate(
                **input_ids,
                max_new_tokens=max_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False,
                temperature=0.01,
            )
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Decode generated text (excluding prompt)
        generated_text = self.tokenizer.decode(output[0, prompt_tokens:], skip_special_tokens=True)
        
        # Extract predicted length and actual response
        predicted_length, actual_response = self._parse_response(generated_text)
        
        # Count actual tokens
        actual_tokens = len(self.tokenizer.encode(actual_response, add_special_tokens=False))
        
        return {
            'predicted_tokens': predicted_length,
            'actual_tokens': actual_tokens,
            'response': actual_response,
            'elapsed_ms': elapsed_ms,
            'prompt_tokens': prompt_tokens,
        }
    
    def _parse_response(self, text: str) -> Tuple[Optional[int], str]:
        """Parse predicted length and actual response from generated text"""
        lines = text.strip().split('\n')
        predicted_length = None
        actual_response = text.strip()
        
        for i, line in enumerate(lines):
            # First line is pure number
            if i == 0 and line.strip().isdigit():
                predicted_length = int(line.strip())
                actual_response = '\n'.join(lines[1:]).strip()
                break
            
            # Various formats: "Predicted length: 29", "**Predicted Code Length: 73**", etc.
            match = re.search(
                r'\*?\*?predicted?\s*(?:length|tokens?|code\s*length)?\s*(?:of\s*(?:the\s*)?(?:answer|code|response))?\s*:?\s*(\d+)\*?\*?',
                line, re.IGNORECASE
            )
            if match:
                predicted_length = int(match.group(1))
                actual_response = '\n'.join(lines[i+1:]).strip()
                break
        
        return predicted_length, actual_response


class LlamaCppBenchmark:
    """Benchmark using llama.cpp server (one-shot prediction+generation via Chat API)"""
    
    def __init__(self, server_url: str = "http://localhost:8080"):
        self.server_url = server_url
        print(f"[llama.cpp] Connecting to {server_url}...")
        
        # Check server health
        try:
            response = requests.get(f"{self.server_url}/health", timeout=5)
            if response.status_code == 200:
                print("[llama.cpp] Server connected")
            else:
                raise Exception(f"Server not healthy: {response.status_code}")
        except Exception as e:
            raise Exception(f"Cannot connect to llama-server: {e}")
    
    def generate_with_prediction(self, context: str, query: str, max_tokens: int = 512) -> Dict:
        """One-shot: predict length + generate via Chat API (proper EOS handling)"""
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"""Based on the following document:

{context}

Request: {query}

Before generating the response, first output a single number indicating the predicted length of your response (number of tokens), then provide the actual response."""}
        ]
        
        payload = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.01,
            "stream": False,
        }
        
        start_time = time.time()
        
        response = requests.post(
            f"{self.server_url}/v1/chat/completions",
            json=payload,
            timeout=300
        )
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        if response.status_code != 200:
            return {
                'predicted_tokens': None,
                'actual_tokens': 0,
                'response': '',
                'elapsed_ms': elapsed_ms,
                'error': f"HTTP {response.status_code}",
            }
        
        result = response.json()
        generated_text = result['choices'][0]['message']['content']
        finish_reason = result['choices'][0].get('finish_reason', 'unknown')
        
        # Get token counts
        usage = result.get('usage', {})
        prompt_tokens = usage.get('prompt_tokens', 0)
        completion_tokens = usage.get('completion_tokens', 0)
        
        # Parse predicted length and actual response
        predicted_length, actual_response = self._parse_response(generated_text)
        
        # Use server's token count, or estimate from actual response
        if completion_tokens > 0:
            actual_tokens = completion_tokens
        else:
            actual_tokens = self._count_tokens(actual_response)
        
        return {
            'predicted_tokens': predicted_length,
            'actual_tokens': actual_tokens,
            'response': actual_response,
            'elapsed_ms': elapsed_ms,
            'prompt_tokens': prompt_tokens,
            'finish_reason': finish_reason,
        }
    
    def _parse_response(self, text: str) -> Tuple[Optional[int], str]:
        """Parse predicted length and actual response"""
        lines = text.strip().split('\n')
        predicted_length = None
        actual_response = text.strip()
        
        for i, line in enumerate(lines):
            if i == 0 and line.strip().isdigit():
                predicted_length = int(line.strip())
                actual_response = '\n'.join(lines[1:]).strip()
                break
            
            match = re.search(
                r'\*?\*?predicted?\s*(?:length|tokens?|code\s*length)?\s*(?:of\s*(?:the\s*)?(?:answer|code|response))?\s*:?\s*(\d+)\*?\*?',
                line, re.IGNORECASE
            )
            if match:
                predicted_length = int(match.group(1))
                actual_response = '\n'.join(lines[i+1:]).strip()
                break
        
        return predicted_length, actual_response
    
    def _count_tokens(self, text: str) -> int:
        """Estimate token count using server's tokenize endpoint"""
        try:
            response = requests.post(
                f"{self.server_url}/tokenize",
                json={"content": text},
                timeout=10
            )
            if response.status_code == 200:
                return len(response.json().get("tokens", []))
        except:
            pass
        return len(text) // 4  # Fallback


def run_benchmark(backend: str, set_ids: List[int], num_samples: int = 5) -> Dict:
    """Run benchmark on specified context sets"""
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize backend
    if backend == "huggingface":
        engine = HuggingFaceBenchmark()
    else:  # llamacpp
        engine = LlamaCppBenchmark(LLAMA_SERVER_URL)
    
    all_results = []
    
    for set_id in set_ids:
        print(f"\n{'='*60}")
        print(f"[{backend}] Processing Set {set_id}")
        print(f"{'='*60}")
        
        context_set = load_context_set(set_id)
        contexts = context_set['contexts']
        queries = context_set['queries']
        
        # Sample contexts
        sampled_contexts = contexts[:num_samples]
        
        for ctx in sampled_contexts:
            ctx_id = ctx['context_id']
            context_text = ctx['text']
            context_tokens = ctx['token_count']
            
            # Get queries for this context
            ctx_queries = [q for q in queries if q['context_id'] == ctx_id][:1]  # Use first query
            
            if not ctx_queries:
                continue
            
            query = ctx_queries[0]
            query_text = query['query']
            gt_tokens = query['response_token_count']
            
            print(f"\n  Context {ctx_id}: {context_tokens} tokens, GT response: {gt_tokens} tokens")
            
            try:
                result = engine.generate_with_prediction(context_text, query_text)
                
                predicted = result['predicted_tokens']
                actual = result['actual_tokens']
                
                if predicted and actual > 0:
                    error_pct = abs(predicted - actual) / actual * 100
                else:
                    error_pct = None
                
                print(f"    Predicted: {predicted}, Actual: {actual}, "
                      f"Error: {error_pct:.1f}%" if error_pct else "    Predicted: N/A")
                
                all_results.append({
                    'set_id': set_id,
                    'context_id': ctx_id,
                    'context_tokens': context_tokens,
                    'gt_response_tokens': gt_tokens,
                    'predicted_tokens': predicted,
                    'actual_tokens': actual,
                    'error_pct': round(error_pct, 2) if error_pct else None,
                    'elapsed_ms': round(result['elapsed_ms'], 2),
                    'finish_reason': result.get('finish_reason', 'N/A'),
                })
                
            except Exception as e:
                print(f"    Error: {e}")
                continue
    
    # Calculate summary statistics
    valid_errors = [r['error_pct'] for r in all_results if r['error_pct'] is not None]
    
    summary = {
        'backend': backend,
        'total_samples': len(all_results),
        'valid_predictions': len(valid_errors),
        'avg_error_pct': round(statistics.mean(valid_errors), 2) if valid_errors else None,
        'median_error_pct': round(statistics.median(valid_errors), 2) if valid_errors else None,
        'std_error_pct': round(statistics.stdev(valid_errors), 2) if len(valid_errors) > 1 else None,
        'min_error_pct': round(min(valid_errors), 2) if valid_errors else None,
        'max_error_pct': round(max(valid_errors), 2) if valid_errors else None,
    }
    
    # Save results
    output_file = OUTPUT_DIR / f"benchmark_{backend}.json"
    with open(output_file, 'w') as f:
        json.dump({'summary': summary, 'results': all_results}, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"[{backend}] Summary")
    print(f"{'='*60}")
    print(f"  Total samples: {summary['total_samples']}")
    print(f"  Valid predictions: {summary['valid_predictions']}")
    print(f"  Avg error: {summary['avg_error_pct']}%")
    print(f"  Median error: {summary['median_error_pct']}%")
    print(f"  Std error: {summary['std_error_pct']}%")
    print(f"  Range: {summary['min_error_pct']}% - {summary['max_error_pct']}%")
    print(f"\nResults saved to: {output_file}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(description='Unified Prediction Benchmark')
    parser.add_argument('--backend', type=str, choices=['huggingface', 'llamacpp', 'both'],
                        default='both', help='Backend to benchmark')
    parser.add_argument('--sets', type=str, default='0',
                        help='Comma-separated set IDs (e.g., "0,1,2")')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of contexts to sample per set')
    args = parser.parse_args()
    
    set_ids = [int(x) for x in args.sets.split(',')]
    
    print(f"\n{'#'*60}")
    print(f"# Unified Prediction Benchmark")
    print(f"# Context Sets: {CONTEXT_SETS_DIR}")
    print(f"# Sets: {set_ids}")
    print(f"# Samples per set: {args.samples}")
    print(f"{'#'*60}")
    
    results = {}
    
    if args.backend in ['llamacpp', 'both']:
        try:
            results['llamacpp'] = run_benchmark('llamacpp', set_ids, args.samples)
        except Exception as e:
            print(f"llama.cpp benchmark failed: {e}")
    
    if args.backend in ['huggingface', 'both']:
        try:
            results['huggingface'] = run_benchmark('huggingface', set_ids, args.samples)
        except Exception as e:
            print(f"HuggingFace benchmark failed: {e}")
    
    # Comparison
    if len(results) == 2:
        print(f"\n{'='*60}")
        print("COMPARISON: HuggingFace vs llama.cpp")
        print(f"{'='*60}")
        print(f"{'Metric':<25} {'HuggingFace':>15} {'llama.cpp':>15}")
        print(f"{'-'*55}")
        
        hf = results.get('huggingface', {})
        lc = results.get('llamacpp', {})
        
        print(f"{'Avg Error (%)':<25} {hf.get('avg_error_pct', 'N/A'):>15} {lc.get('avg_error_pct', 'N/A'):>15}")
        print(f"{'Median Error (%)':<25} {hf.get('median_error_pct', 'N/A'):>15} {lc.get('median_error_pct', 'N/A'):>15}")
        print(f"{'Std Error (%)':<25} {hf.get('std_error_pct', 'N/A'):>15} {lc.get('std_error_pct', 'N/A'):>15}")
        print(f"{'Valid Predictions':<25} {hf.get('valid_predictions', 'N/A'):>15} {lc.get('valid_predictions', 'N/A'):>15}")


if __name__ == "__main__":
    main()
