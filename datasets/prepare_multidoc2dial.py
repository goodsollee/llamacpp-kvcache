#!/usr/bin/env python3
"""
Prepare MultiDoc2Dial dataset for KV cache experiments.

Creates experiment sets with:
- 5 contexts per set (1K-2K tokens each)
- 20 sets total
- Each set has associated queries and ground truth responses
"""

import json
import os
import random
from pathlib import Path
from typing import List, Dict, Any
import tiktoken  # For accurate token counting

# Paths
BASE_DIR = Path(__file__).parent
RAW_DATA_DIR = BASE_DIR / "raw_dataset" / "multidoc2dial" / "data" / "multidoc2dial"
OUTPUT_DIR = BASE_DIR / "processed" / "multidoc2dial_experiment"

# Configuration
NUM_SETS = 20
CONTEXTS_PER_SET = 5
MIN_TOKENS = 1000
MAX_TOKENS = 2000
SEED = 42


def count_tokens(text: str, tokenizer) -> int:
    """Count tokens using tiktoken (GPT-style tokenizer as approximation)."""
    return len(tokenizer.encode(text))


def load_data():
    """Load document and dialogue data."""
    with open(RAW_DATA_DIR / "multidoc2dial_doc.json") as f:
        doc_data = json.load(f)
    
    with open(RAW_DATA_DIR / "multidoc2dial_dial_train.json") as f:
        dial_data = json.load(f)
    
    return doc_data, dial_data


def extract_documents_in_range(doc_data: dict, tokenizer, min_tokens: int, max_tokens: int) -> List[Dict]:
    """Extract documents within token range."""
    documents = []
    
    for domain in doc_data['doc_data']:
        for doc_id, doc in doc_data['doc_data'][domain].items():
            text = doc.get('doc_text', '')
            token_count = count_tokens(text, tokenizer)
            
            if min_tokens <= token_count <= max_tokens:
                documents.append({
                    'doc_id': doc_id,
                    'domain': domain,
                    'title': doc.get('title', ''),
                    'text': text,
                    'token_count': token_count
                })
    
    return documents


def find_dialogues_for_document(dial_data: dict, doc_id: str) -> List[Dict]:
    """Find dialogues that reference a specific document."""
    matching_dialogues = []
    
    for domain in dial_data['dial_data']:
        for dialogue in dial_data['dial_data'][domain]:
            for turn in dialogue.get('turns', []):
                refs = turn.get('references', [])
                for ref in refs:
                    if ref.get('doc_id') == doc_id:
                        matching_dialogues.append(dialogue)
                        break
                else:
                    continue
                break
    
    return matching_dialogues


def extract_qa_pairs(dialogue: dict) -> List[Dict]:
    """Extract question-answer pairs from a dialogue."""
    qa_pairs = []
    turns = dialogue.get('turns', [])
    
    for i in range(len(turns) - 1):
        if turns[i]['role'] == 'user' and turns[i + 1]['role'] == 'agent':
            qa_pairs.append({
                'query': turns[i]['utterance'],
                'response': turns[i + 1]['utterance'],
                'references': turns[i].get('references', [])
            })
    
    return qa_pairs


def create_experiment_sets(documents: List[Dict], dial_data: dict, 
                           num_sets: int, contexts_per_set: int) -> List[Dict]:
    """Create experiment sets with contexts and queries."""
    random.seed(SEED)
    
    # Shuffle documents
    shuffled_docs = documents.copy()
    random.shuffle(shuffled_docs)
    
    # Need num_sets * contexts_per_set documents
    required = num_sets * contexts_per_set
    if len(shuffled_docs) < required:
        print(f"Warning: Only {len(shuffled_docs)} docs available, need {required}")
        # Repeat documents if needed
        while len(shuffled_docs) < required:
            shuffled_docs.extend(documents)
        shuffled_docs = shuffled_docs[:required]
    
    experiment_sets = []
    
    for set_idx in range(num_sets):
        start = set_idx * contexts_per_set
        end = start + contexts_per_set
        set_docs = shuffled_docs[start:end]
        
        contexts = []
        queries = []
        
        for doc in set_docs:
            context = {
                'context_id': len(contexts),
                'doc_id': doc['doc_id'],
                'domain': doc['domain'],
                'title': doc['title'],
                'text': doc['text'],
                'token_count': doc['token_count']
            }
            contexts.append(context)
            
            # Find associated dialogues
            dialogues = find_dialogues_for_document(dial_data, doc['doc_id'])
            
            for dial in dialogues[:2]:  # Max 2 dialogues per doc
                qa_pairs = extract_qa_pairs(dial)
                for qa in qa_pairs[:3]:  # Max 3 QA pairs per dialogue
                    queries.append({
                        'query_id': len(queries),
                        'context_id': context['context_id'],
                        'query': qa['query'],
                        'ground_truth_response': qa['response'],
                        'response_token_count': count_tokens(qa['response'], tokenizer)
                    })
        
        experiment_set = {
            'set_id': set_idx,
            'num_contexts': len(contexts),
            'num_queries': len(queries),
            'total_context_tokens': sum(c['token_count'] for c in contexts),
            'contexts': contexts,
            'queries': queries
        }
        
        experiment_sets.append(experiment_set)
    
    return experiment_sets


def save_experiment_sets(experiment_sets: List[Dict], output_dir: Path):
    """Save experiment sets to files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save full dataset
    with open(output_dir / "experiment_sets.json", 'w') as f:
        json.dump(experiment_sets, f, indent=2)
    
    # Save summary
    summary = {
        'num_sets': len(experiment_sets),
        'contexts_per_set': CONTEXTS_PER_SET,
        'token_range': f"{MIN_TOKENS}-{MAX_TOKENS}",
        'sets': []
    }
    
    for exp_set in experiment_sets:
        summary['sets'].append({
            'set_id': exp_set['set_id'],
            'num_contexts': exp_set['num_contexts'],
            'num_queries': exp_set['num_queries'],
            'total_tokens': exp_set['total_context_tokens']
        })
    
    with open(output_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Save individual sets
    sets_dir = output_dir / "sets"
    sets_dir.mkdir(exist_ok=True)
    
    for exp_set in experiment_sets:
        set_file = sets_dir / f"set_{exp_set['set_id']:02d}.json"
        with open(set_file, 'w') as f:
            json.dump(exp_set, f, indent=2)
    
    print(f"Saved {len(experiment_sets)} experiment sets to {output_dir}")


if __name__ == "__main__":
    print("Loading data...")
    doc_data, dial_data = load_data()
    
    print("Initializing tokenizer...")
    try:
        tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
    except:
        # Fallback to simple estimation
        class SimpleTokenizer:
            def encode(self, text):
                return text.split()  # Rough word-based estimation
        tokenizer = SimpleTokenizer()
        print("Using simple word-based tokenizer (install tiktoken for accuracy)")
    
    print(f"Extracting documents in {MIN_TOKENS}-{MAX_TOKENS} token range...")
    documents = extract_documents_in_range(doc_data, tokenizer, MIN_TOKENS, MAX_TOKENS)
    print(f"Found {len(documents)} documents in range")
    
    print(f"Creating {NUM_SETS} experiment sets with {CONTEXTS_PER_SET} contexts each...")
    experiment_sets = create_experiment_sets(documents, dial_data, NUM_SETS, CONTEXTS_PER_SET)
    
    print("Saving experiment sets...")
    save_experiment_sets(experiment_sets, OUTPUT_DIR)
    
    # Print summary
    print("\n=== Summary ===")
    total_queries = sum(s['num_queries'] for s in experiment_sets)
    total_tokens = sum(s['total_context_tokens'] for s in experiment_sets)
    print(f"Total sets: {len(experiment_sets)}")
    print(f"Total contexts: {len(experiment_sets) * CONTEXTS_PER_SET}")
    print(f"Total queries: {total_queries}")
    print(f"Total context tokens: {total_tokens:,}")
    print(f"Average queries per set: {total_queries / len(experiment_sets):.1f}")
