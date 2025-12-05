import json, gzip
import numpy as np
import os
from glob import glob

val_data_root = "wcep/val"
val_data_dirs = sorted(glob(f"{val_data_root}/cluster*"))

output_root = "hafs_query"
n_contexts = 4
target_context_length = 1000  # target length in words
aggregate_response_length = 10
decoding_length_per_context = 20

for sequence_idx in range(10):
    #sequence_idx = 1
    output_dir = f"{output_root}/{n_contexts}contexts/{sequence_idx:04d}"

    if os.path.exists(output_dir):
        os.system(f"rm -rf {output_dir}")

    output_context_dir = f"{output_dir}/context"
    output_query_dir = f"{output_dir}/query"
    output_kvcache_dir = f"{output_dir}/kvcache"
    os.makedirs(output_context_dir, exist_ok=True)
    os.makedirs(output_query_dir, exist_ok=True)
    os.makedirs(output_kvcache_dir, exist_ok=True)

    cluster_idx = np.random.randint(len(val_data_dirs))
    c = val_data_dirs[cluster_idx]
    articles = sorted(glob(os.path.join(c, "article_*.txt")))
    # summary = c['summary']
    # articles = c['articles']
    print(f"Cluster {cluster_idx}/{len(val_data_dirs)}:")
    # print(f"Summary ({len(summary.split())} words): {summary}")
    #print(f"Articles (total {len(articles)}):")

    # find average, 5th, 95th percentiles of article lengths
    # article_lengths = [len(article['text'].split()) for article in articles]
    # avg_length = np.mean(article_lengths)
    # p5_length = np.percentile(article_lengths, 5)
    # p95_length = np.percentile(article_lengths, 95)
    #print(f"Article lengths (avg, 5th, 95th percentile): {avg_length}, {p5_length}, {p95_length}")

    # Metadata structure
    metadata = {
        "n_contexts": n_contexts,
        "contexts": [],
        "aggregate_query": "What is this text about?",
        "aggregate_decoding_length": aggregate_response_length
    }

    # Create n_contexts by concatenating random articles to reach target_context_length
    for context_idx in range(n_contexts):
        # Keep resampling until we get a valid context (not exceeding 1.1x target)
        while True:
            # Randomly select articles and concatenate until reaching target length
            combined_context = ""
            combined_kvcache_sources = []
            combined_article_info = []
            current_length = 0
            
            # Shuffle article indices for random selection
            available_idxs = list(range(len(articles)))
            np.random.shuffle(available_idxs)
            
            # Keep adding articles until we reach target length
            for idx in available_idxs:
                article_path = articles[idx]
                with open(article_path, 'r') as f:
                    article_text = f.read()
                
                article_word_count = len(article_text.split())
                
                # Add this article to the combined context
                if combined_context:
                    combined_context += "\n\n" + article_text
                else:
                    combined_context = article_text
                
                current_length += article_word_count
                combined_kvcache_sources.append(article_path.strip(".txt") + ".bin")
                combined_article_info.append(article_path)
                
                # Stop if we've reached or exceeded target length
                if current_length >= target_context_length:
                    break
            
            # Check if we exceeded by more than 10%
            if current_length <= target_context_length * 1.1:
                # Valid context, break out of while loop
                break
            # Otherwise, continue while loop to resample
        
        # Save the combined context
        context_filename = f"{context_idx:02d}.txt"
        with open(os.path.join(output_context_dir, context_filename), 'w') as f:
            f.write(combined_context)

        query = "What is this text about?"
        query_filename = f"{context_idx:02d}.txt"
        with open(os.path.join(output_query_dir, query_filename), 'w') as f:
            f.write(query)
        
        # For kvcache, we'll use the first article's kvcache as a placeholder
        # Note: This may need adjustment based on your kvcache concatenation strategy
        kvcache_filename = f"{context_idx:02d}.bin"
        if combined_kvcache_sources:
            os.system(f"cp {combined_kvcache_sources[0]} {os.path.join(output_kvcache_dir, kvcache_filename)}")

        # Add context metadata
        metadata["contexts"].append({
            "query_file": f"query/{query_filename}",
            "context_file": f"context/{context_filename}",
            "kvcache_file": f"kvcache/{kvcache_filename}",
            "data_info": combined_article_info,
            "context_length_words": current_length,
            "num_articles_combined": len(combined_article_info),
            "decoding_length": decoding_length_per_context,
        })

    # Save metadata as JSON
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMetadata saved to: {metadata_path}")
    print(f"Total contexts: {len(metadata['contexts'])}")