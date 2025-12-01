import json, gzip
import numpy as np
import os

def read_jsonl_gz(path):
    with gzip.open(path) as f:
        for l in f:
            yield json.loads(l)

val_data = list(read_jsonl_gz('wcep/val.jsonl.gz'))

#for cluster_idx in range(len(val_data)):
for cluster_idx in range(10,11):
    c = val_data[cluster_idx]
    summary = c['summary']
    articles = c['articles']
    print(f"Cluster {cluster_idx}/{len(val_data)}:")
    print(f"Summary ({len(summary.split())} words): {summary}")
    print(f"Articles (total {len(articles)}):")

    # find average, 5th, 95th percentiles of article lengths
    article_lengths = [len(article['text'].split()) for article in articles]
    avg_length = np.mean(article_lengths)
    p5_length = np.percentile(article_lengths, 5)
    p95_length = np.percentile(article_lengths, 95)
    print(f"Article lengths (avg, 5th, 95th percentile): {avg_length}, {p5_length}, {p95_length}")

    # save summary and article texts to file
    output_dir = f'wcep/val/cluster_{cluster_idx:04d}'
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write(summary)
    for article_idx, article in enumerate(articles):
        text = article['text']
        if article_idx % 5 == 0:
            with open(os.path.join(output_dir, f'article_{article_idx:04d}.txt'), 'w') as f:
                f.write(text)

    # for idx, article in enumerate(articles):
    #     text = article['text']
    #     print(f"---------------- article #{idx}, {len(text.split())} words ----------------")
    #     print(f"{text}")
    #     print(f"----------------------------------------------------------------------------")