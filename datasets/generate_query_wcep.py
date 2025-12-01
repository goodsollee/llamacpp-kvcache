import json, gzip
import numpy as np
import os
from glob import glob

# def read_jsonl_gz(path):
#     with gzip.open(path) as f:
#         for l in f:
#             yield json.loads(l)

# val_data = list(read_jsonl_gz('wcep/val.jsonl.gz'))

val_data_root = "wcep/val"
val_data_dirs = sorted(glob(f"{val_data_root}/cluster*"))

output_root = "hafs_query"
n_contexts = 3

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

    # select random n_contexts non-overlapping articles
    selected_article_idxs = np.random.choice(len(articles), size=n_contexts, replace=False)
    selected_articles = [articles[idx] for idx in selected_article_idxs]

    # Metadata structure
    metadata = {
        "n_contexts": n_contexts,
        "contexts": [],
        "aggregate_query": "What is this text about?",
        "aggregate_decoding_length": 50  # TODO: Set appropriate value
    }

    for article_idx, article in enumerate(selected_articles):
        #context = article['text']
        with open(article, 'r') as f:
            context = f.read()
        context_filename = f"{article_idx:02d}.txt"
        with open(os.path.join(output_context_dir, context_filename), 'w') as f:
            f.write(context)

        query = "What is this text about?"
        query_filename = f"{article_idx:02d}.txt"
        with open(os.path.join(output_query_dir, query_filename), 'w') as f:
            f.write(query)
        
        kvcache_filename = f"{article_idx:02d}.bin"
        kvcache_source = article.strip(".txt")+".bin"
        os.system(f"cp {kvcache_source} {os.path.join(output_kvcache_dir, kvcache_filename)}")

        # Add context metadata
        metadata["contexts"].append({
            "query_file": f"query/{query_filename}",
            "context_file": f"context/{context_filename}",
            "kvcache_file": f"kvcache/{kvcache_filename}",
            #"data_info": f"wcep/val/cluster{int(cluster_idx)}/article{int(selected_article_idxs[article_idx])}",
            "data_info": article,
            "context_length_words": len(context.split()),
            "decoding_length": 20,  # TODO: Set appropriate value per context
        })

    # Save metadata as JSON
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMetadata saved to: {metadata_path}")
    print(f"Total contexts: {len(metadata['contexts'])}")