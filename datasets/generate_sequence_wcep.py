import os
import numpy as np

query_root = "hafs_query"

output_root = "hafs_sequence"
n_contexts = 3
output_dir = os.path.join(output_root, f"{n_contexts}contexts")
if os.path.exists(output_dir):
    os.system(f"rm -rf {output_dir}")
os.makedirs(output_dir, exist_ok=True)

query_per_sequence = 15
sequence_idx = 1

output_path = os.path.join(output_dir, f"{sequence_idx:03d}.csv")
with open(output_path, "w") as f:
    for _ in range(query_per_sequence):
        query_dir = os.path.join(query_root, f"{n_contexts}contexts")
        num_queries = len(os.listdir(query_dir))
        query_idx = np.random.randint(0, num_queries)

        metadata_path = os.path.join(query_dir, f"{query_idx:04d}")
        f.write(f"{metadata_path}\n")

f.close()

                             