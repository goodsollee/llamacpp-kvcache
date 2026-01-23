#!/usr/bin/env python3
"""
Generate WCEP-MDS context sets with 1k-2k tokens per context.
Creates 20 sets, each with 5 contexts, similar to multidoc2dial_experiment/sets format.
"""

import json
import os
from pathlib import Path
from transformers import AutoTokenizer

# Configuration
NUM_SETS = 20
CONTEXTS_PER_SET = 5
MIN_TOKENS = 1000
MAX_TOKENS = 2000
QUERIES_PER_CONTEXT = 6  # Total 30 queries per set (5 contexts × 6 queries)

# Paths
WCEP_PATH = Path("/home/juheon/webrtc/src/third_party/llamacpp-kvcache/datasets/raw_dataset/wcep-mds-dataset/data/wcp-mds-dataset/val.jsonl")
OUTPUT_DIR = Path("/home/juheon/webrtc/src/third_party/llamacpp-kvcache/datasets/wcep_experiment/sets")

def load_tokenizer():
    """Load Qwen tokenizer for token counting."""
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
    return tokenizer

def count_tokens(text: str, tokenizer) -> int:
    """Count tokens in text."""
    return len(tokenizer.encode(text))

def load_wcep_data():
    """Load WCEP-MDS validation data."""
    print(f"Loading WCEP data from {WCEP_PATH}...")
    data = []
    with open(WCEP_PATH, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    print(f"Loaded {len(data)} clusters")
    return data

def extract_contexts_from_cluster(cluster: dict, tokenizer) -> list:
    """
    Extract contexts from a cluster by combining articles to reach 1k-2k tokens.
    Returns list of (context_text, token_count, summary, summary_tokens, title) tuples.
    """
    articles = cluster.get('articles', [])
    summary = cluster.get('summary', '')
    summary_tokens = count_tokens(summary, tokenizer)
    cluster_id = cluster.get('id', 'unknown')
    date = cluster.get('date', 'unknown')
    
    contexts = []
    current_text = ""
    current_tokens = 0
    article_titles = []
    
    for article in articles:
        title = article.get('title', '')
        text = article.get('text', '')
        article_text = f"### {title}\n{text}\n\n"
        article_tokens = count_tokens(article_text, tokenizer)
        
        # If adding this article exceeds MAX_TOKENS, save current context
        if current_tokens + article_tokens > MAX_TOKENS and current_tokens >= MIN_TOKENS:
            contexts.append({
                'text': current_text.strip(),
                'token_count': current_tokens,
                'summary': summary,
                'summary_tokens': summary_tokens,
                'title': ' | '.join(article_titles[:2]),  # Use first 2 titles
                'cluster_id': cluster_id,
                'date': date
            })
            current_text = ""
            current_tokens = 0
            article_titles = []
        
        # Add article to current context
        current_text += article_text
        current_tokens += article_tokens
        article_titles.append(title[:50])
        
        # If we have enough tokens, save this context
        if MIN_TOKENS <= current_tokens <= MAX_TOKENS:
            contexts.append({
                'text': current_text.strip(),
                'token_count': current_tokens,
                'summary': summary,
                'summary_tokens': summary_tokens,
                'title': ' | '.join(article_titles[:2]),
                'cluster_id': cluster_id,
                'date': date
            })
            current_text = ""
            current_tokens = 0
            article_titles = []
    
    return contexts

def generate_queries_for_context(context: dict) -> list:
    """
    Generate queries for a context.
    For WCEP, the main task is summarization.
    """
    queries = []
    
    # Query templates for summarization task
    query_templates = [
        "Summarize the key events described in the articles above.",
        "What are the main points of the news articles?",
        "Provide a brief summary of the events described.",
        "What happened according to these articles?",
        "Write a concise summary of the news coverage.",
        "Summarize the articles in a few sentences.",
    ]
    
    summary = context['summary']
    summary_tokens = context['summary_tokens']
    
    for i, query in enumerate(query_templates[:QUERIES_PER_CONTEXT]):
        queries.append({
            'query_id': i,
            'query': query,
            'ground_truth_response': summary,
            'response_token_count': summary_tokens
        })
    
    return queries

def main():
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    tokenizer = load_tokenizer()
    
    # Load WCEP data
    wcep_data = load_wcep_data()
    
    # Extract all valid contexts (1k-2k tokens)
    print("Extracting contexts with 1k-2k tokens...")
    all_contexts = []
    for cluster in wcep_data:
        contexts = extract_contexts_from_cluster(cluster, tokenizer)
        all_contexts.extend(contexts)
    
    print(f"Extracted {len(all_contexts)} contexts with 1k-2k tokens")
    
    # Need at least NUM_SETS * CONTEXTS_PER_SET contexts
    required = NUM_SETS * CONTEXTS_PER_SET
    if len(all_contexts) < required:
        print(f"Warning: Only {len(all_contexts)} contexts available, need {required}")
        print("Adjusting number of sets...")
        actual_sets = len(all_contexts) // CONTEXTS_PER_SET
    else:
        actual_sets = NUM_SETS
    
    print(f"Creating {actual_sets} sets with {CONTEXTS_PER_SET} contexts each...")
    
    # Create sets
    context_idx = 0
    for set_id in range(actual_sets):
        set_data = {
            'set_id': set_id,
            'source': 'wcep-mds',
            'num_contexts': CONTEXTS_PER_SET,
            'num_queries': CONTEXTS_PER_SET * QUERIES_PER_CONTEXT,
            'total_context_tokens': 0,
            'contexts': [],
            'queries': []
        }
        
        query_global_id = 0
        for ctx_id in range(CONTEXTS_PER_SET):
            ctx = all_contexts[context_idx]
            context_idx += 1
            
            context_entry = {
                'context_id': ctx_id,
                'doc_id': ctx['cluster_id'],
                'domain': 'news',
                'title': ctx['title'],
                'text': ctx['text'],
                'token_count': ctx['token_count'],
                'date': ctx['date']
            }
            set_data['contexts'].append(context_entry)
            set_data['total_context_tokens'] += ctx['token_count']
            
            # Generate queries for this context
            queries = generate_queries_for_context(ctx)
            for q in queries:
                set_data['queries'].append({
                    'query_id': query_global_id,
                    'context_id': ctx_id,
                    'query': q['query'],
                    'ground_truth_response': q['ground_truth_response'],
                    'response_token_count': q['response_token_count']
                })
                query_global_id += 1
        
        # Save set
        output_path = OUTPUT_DIR / f"set_{set_id:02d}.json"
        with open(output_path, 'w') as f:
            json.dump(set_data, f, indent=2)
        
        avg_tokens = set_data['total_context_tokens'] / CONTEXTS_PER_SET
        print(f"  Set {set_id:02d}: {CONTEXTS_PER_SET} contexts, avg {avg_tokens:.0f} tokens/context")
    
    print(f"\nDone! Created {actual_sets} sets in {OUTPUT_DIR}")
    
    # Print summary
    print("\nSummary:")
    print(f"  - Total sets: {actual_sets}")
    print(f"  - Contexts per set: {CONTEXTS_PER_SET}")
    print(f"  - Queries per set: {CONTEXTS_PER_SET * QUERIES_PER_CONTEXT}")
    print(f"  - Token range: {MIN_TOKENS}-{MAX_TOKENS}")

if __name__ == "__main__":
    main()
