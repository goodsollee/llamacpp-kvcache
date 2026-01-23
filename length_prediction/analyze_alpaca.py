#!/usr/bin/env python3
"""
Analyze Alpaca dataset length distribution - focusing on QUERY (instruction + input)
"""

import json
from collections import Counter
from pathlib import Path

def analyze_alpaca(data_path: str = "alpaca_data.json"):
    """Analyze length distribution of Alpaca dataset"""
    
    print("Loading Alpaca dataset...")
    with open(data_path, "r") as f:
        data = json.load(f)
    
    print(f"Total samples: {len(data):,}")
    
    # Character-based length analysis
    instruction_lengths = []
    input_lengths = []
    output_lengths = []
    total_input_lengths = []  # instruction + input
    
    # Word-based query lengths (instruction + input)
    query_word_lengths = []
    
    for item in data:
        inst_len = len(item["instruction"])
        inp_len = len(item["input"]) if item["input"] else 0
        out_len = len(item["output"])
        
        instruction_lengths.append(inst_len)
        input_lengths.append(inp_len)
        output_lengths.append(out_len)
        total_input_lengths.append(inst_len + inp_len)
        
        # Query = instruction + input (words)
        query_text = item["instruction"] + " " + (item["input"] if item["input"] else "")
        query_word_lengths.append(len(query_text.split()))
    
    # Word-based length (approximate token count)
    output_word_lengths = [len(item["output"].split()) for item in data]
    
    # Statistics
    def print_stats(name, lengths):
        import statistics
        print(f"\n{name}:")
        print(f"  Min: {min(lengths):,}")
        print(f"  Max: {max(lengths):,}")
        print(f"  Mean: {statistics.mean(lengths):,.1f}")
        print(f"  Median: {statistics.median(lengths):,.1f}")
        print(f"  Std: {statistics.stdev(lengths):,.1f}")
    
    print("\n" + "="*60)
    print("CHARACTER LENGTH STATISTICS")
    print("="*60)
    
    print_stats("Instruction", instruction_lengths)
    print_stats("Input", [l for l in input_lengths if l > 0])
    print_stats("Output", output_lengths)
    print_stats("Total Input (instruction + input)", total_input_lengths)
    
    print("\n" + "="*60)
    print("QUERY LENGTH DISTRIBUTION (instruction + input, by words)")
    print("="*60)
    
    # Query length buckets (words)
    query_buckets = [
        (0, 10, "Very Short (0-10 words)"),
        (10, 20, "Short (10-20 words)"),
        (20, 50, "Medium (20-50 words)"),
        (50, 100, "Long (50-100 words)"),
        (100, 200, "Very Long (100-200 words)"),
        (200, 500, "Extra Long (200-500 words)"),
        (500, float('inf'), "Huge (500+ words)"),
    ]
    
    print(f"\n{'Bucket':<30} {'Count':>10} {'Percentage':>12}")
    print("-" * 55)
    
    for low, high, name in query_buckets:
        count = sum(1 for l in query_word_lengths if low <= l < high)
        pct = count / len(query_word_lengths) * 100
        print(f"{name:<30} {count:>10,} {pct:>11.1f}%")
    
    # Estimated token distribution for query
    query_token_lengths = [int(w * 1.3) for w in query_word_lengths]
    
    print("\n" + "="*60)
    print("QUERY ESTIMATED TOKEN LENGTH DISTRIBUTION")
    print("="*60)
    
    token_buckets = [
        (0, 20, "0-20 tokens"),
        (20, 50, "20-50 tokens"),
        (50, 100, "50-100 tokens"),
        (100, 200, "100-200 tokens"),
        (200, 500, "200-500 tokens"),
        (500, 1000, "500-1000 tokens"),
        (1000, float('inf'), "1000+ tokens"),
    ]
    
    print(f"\n{'Bucket':<20} {'Count':>10} {'Percentage':>12}")
    print("-" * 45)
    
    for low, high, name in token_buckets:
        count = sum(1 for l in query_token_lengths if low <= l < high)
        pct = count / len(query_token_lengths) * 100
        print(f"{name:<20} {count:>10,} {pct:>11.1f}%")
    
    # Query statistics
    import statistics
    print("\n" + "="*60)
    print("QUERY STATISTICS")
    print("="*60)
    print(f"\nWords:")
    print(f"  Min: {min(query_word_lengths)}")
    print(f"  Max: {max(query_word_lengths)}")
    print(f"  Mean: {statistics.mean(query_word_lengths):.1f}")
    print(f"  Median: {statistics.median(query_word_lengths):.1f}")
    print(f"  Std: {statistics.stdev(query_word_lengths):.1f}")
    
    print(f"\nEstimated Tokens:")
    print(f"  Min: {min(query_token_lengths)}")
    print(f"  Max: {max(query_token_lengths)}")
    print(f"  Mean: {statistics.mean(query_token_lengths):.1f}")
    print(f"  Median: {statistics.median(query_token_lengths):.1f}")
    
    print("\n" + "="*60)
    print("OUTPUT LENGTH DISTRIBUTION (by words, ~tokens)")
    print("="*60)
    
    # Word length buckets
    buckets = [
        (0, 10, "Very Short (0-10 words)"),
        (10, 25, "Short (10-25 words)"),
        (25, 50, "Medium-Short (25-50 words)"),
        (50, 100, "Medium (50-100 words)"),
        (100, 200, "Medium-Long (100-200 words)"),
        (200, 500, "Long (200-500 words)"),
        (500, float('inf'), "Very Long (500+ words)"),
    ]
    
    print(f"\n{'Bucket':<30} {'Count':>10} {'Percentage':>12}")
    print("-" * 55)
    
    for low, high, name in buckets:
        count = sum(1 for l in output_word_lengths if low <= l < high)
        pct = count / len(output_word_lengths) * 100
        print(f"{name:<30} {count:>10,} {pct:>11.1f}%")
    
    # Token-based estimation (words * 1.3 ≈ tokens)
    print("\n" + "="*60)
    print("ESTIMATED TOKEN LENGTH DISTRIBUTION")
    print("="*60)
    
    output_token_lengths = [int(w * 1.3) for w in output_word_lengths]
    
    token_buckets = [
        (0, 20, "0-20 tokens"),
        (20, 50, "20-50 tokens"),
        (50, 100, "50-100 tokens"),
        (100, 200, "100-200 tokens"),
        (200, 300, "200-300 tokens"),
        (300, 500, "300-500 tokens"),
        (500, float('inf'), "500+ tokens"),
    ]
    
    print(f"\n{'Bucket':<20} {'Count':>10} {'Percentage':>12}")
    print("-" * 45)
    
    for low, high, name in token_buckets:
        count = sum(1 for l in output_token_lengths if low <= l < high)
        pct = count / len(output_token_lengths) * 100
        print(f"{name:<20} {count:>10,} {pct:>11.1f}%")
    
    # Samples with input vs without
    with_input = sum(1 for item in data if item["input"])
    without_input = len(data) - with_input
    
    print("\n" + "="*60)
    print("INPUT FIELD USAGE")
    print("="*60)
    print(f"With input field: {with_input:,} ({with_input/len(data)*100:.1f}%)")
    print(f"Without input field: {without_input:,} ({without_input/len(data)*100:.1f}%)")
    
    # Show some examples by length
    print("\n" + "="*60)
    print("SAMPLE EXAMPLES BY OUTPUT LENGTH")
    print("="*60)
    
    # Sort by output length
    sorted_data = sorted(data, key=lambda x: len(x["output"].split()))
    
    print("\n--- SHORT EXAMPLE (10-20 words) ---")
    for item in sorted_data:
        wlen = len(item["output"].split())
        if 10 <= wlen <= 20:
            print(f"Instruction: {item['instruction'][:100]}...")
            print(f"Output ({wlen} words): {item['output'][:200]}...")
            break
    
    print("\n--- MEDIUM EXAMPLE (50-70 words) ---")
    for item in sorted_data:
        wlen = len(item["output"].split())
        if 50 <= wlen <= 70:
            print(f"Instruction: {item['instruction'][:100]}...")
            print(f"Output ({wlen} words): {item['output'][:300]}...")
            break
    
    print("\n--- LONG EXAMPLE (150-200 words) ---")
    for item in sorted_data:
        wlen = len(item["output"].split())
        if 150 <= wlen <= 200:
            print(f"Instruction: {item['instruction'][:100]}...")
            print(f"Output ({wlen} words): {item['output'][:400]}...")
            break
    
    return {
        "total_samples": len(data),
        "output_word_lengths": output_word_lengths,
        "output_token_lengths_est": output_token_lengths,
    }


if __name__ == "__main__":
    result = analyze_alpaca()
