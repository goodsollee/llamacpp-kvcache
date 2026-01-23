#!/usr/bin/env python3
"""
Analyze LongBench dataset - context length distribution
Focus on datasets with 1K-2K token contexts
"""

import json
import statistics
from pathlib import Path

def analyze_longbench():
    """Analyze LongBench datasets for context length distribution"""
    
    data_dir = Path("data")
    
    # Datasets to analyze (ordered by expected length)
    datasets_to_check = [
        "multi_news",       # ~2K words - summarization
        "qasper",           # ~3.6K words - paper QA  
        "multifieldqa_en",  # ~4.5K words - single doc QA
        "hotpotqa",         # ~9K words - multi-doc QA
        "musique",          # ~11K words - multi-hop QA
        "narrativeqa",      # ~18K words - story QA
    ]
    
    print("="*70)
    print("LongBench Dataset Analysis - Context Length Distribution")
    print("="*70)
    
    all_results = {}
    
    for dataset_name in datasets_to_check:
        try:
            filepath = data_dir / f"{dataset_name}.jsonl"
            print(f"\nLoading {dataset_name}...")
            
            data = []
            with open(filepath, 'r') as f:
                for line in f:
                    data.append(json.loads(line))
            
            # Analyze lengths
            context_word_lengths = []
            input_word_lengths = []
            total_word_lengths = []
            
            for item in data:
                context_words = len(item['context'].split())
                input_words = len(item['input'].split())
                total_words = context_words + input_words
                
                context_word_lengths.append(context_words)
                input_word_lengths.append(input_words)
                total_word_lengths.append(total_words)
            
            # Estimate tokens (words * 1.3)
            context_token_lengths = [int(w * 1.3) for w in context_word_lengths]
            total_token_lengths = [int(w * 1.3) for w in total_word_lengths]
            
            print(f"\n{'='*60}")
            print(f"Dataset: {dataset_name} ({len(data)} samples)")
            print(f"{'='*60}")
            
            print(f"\nContext (words):")
            print(f"  Min: {min(context_word_lengths):,}")
            print(f"  Max: {max(context_word_lengths):,}")
            print(f"  Mean: {statistics.mean(context_word_lengths):,.1f}")
            print(f"  Median: {statistics.median(context_word_lengths):,.1f}")
            
            print(f"\nContext (estimated tokens):")
            print(f"  Min: {min(context_token_lengths):,}")
            print(f"  Max: {max(context_token_lengths):,}")
            print(f"  Mean: {statistics.mean(context_token_lengths):,.1f}")
            print(f"  Median: {statistics.median(context_token_lengths):,.1f}")
            
            # Token distribution buckets
            token_buckets = [
                (0, 500, "0-500"),
                (500, 1000, "500-1K"),
                (1000, 2000, "1K-2K"),
                (2000, 4000, "2K-4K"),
                (4000, 8000, "4K-8K"),
                (8000, 16000, "8K-16K"),
                (16000, float('inf'), "16K+"),
            ]
            
            print(f"\nContext Token Distribution:")
            for low, high, name in token_buckets:
                count = sum(1 for l in context_token_lengths if low <= l < high)
                pct = count / len(context_token_lengths) * 100
                bar = "█" * int(pct / 5)
                print(f"  {name:>8}: {count:>5} ({pct:>5.1f}%) {bar}")
            
            # Input (query) length
            print(f"\nInput/Query (words):")
            print(f"  Mean: {statistics.mean(input_word_lengths):,.1f}")
            print(f"  Median: {statistics.median(input_word_lengths):,.1f}")
            
            all_results[dataset_name] = {
                "count": len(data),
                "context_tokens_mean": statistics.mean(context_token_lengths),
                "context_tokens_median": statistics.median(context_token_lengths),
                "in_1k_2k_range": sum(1 for l in context_token_lengths if 1000 <= l < 2000),
            }
            
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY - Samples in 1K-2K Token Range")
    print("="*70)
    
    for name, stats in all_results.items():
        pct_in_range = stats["in_1k_2k_range"] / stats["count"] * 100
        print(f"{name:20}: {stats['in_1k_2k_range']:>4} / {stats['count']:>4} samples ({pct_in_range:>5.1f}%) in 1K-2K range")
        print(f"{'':20}  Mean: {stats['context_tokens_mean']:,.0f} tokens, Median: {stats['context_tokens_median']:,.0f} tokens")


if __name__ == "__main__":
    analyze_longbench()
