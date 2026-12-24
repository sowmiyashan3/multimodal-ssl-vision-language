"""Search the FAISS index with the caption embeddings and report latency and recall."""
import argparse
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multimodal_ssl import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=config.FAISS_INDEX)
    parser.add_argument("--embeddings", default=config.VAL_EMBEDDINGS)
    parser.add_argument("--nprobe", type=int, default=10, help="number of clusters to search")
    args = parser.parse_args()

    index = faiss.read_index(str(args.index))
    index.nprobe = args.nprobe
    print("Total vectors:", index.ntotal)

    data = torch.load(args.embeddings, map_location="cpu")
    text_embeds = data["text_embeds"].numpy().astype("float32")
    faiss.normalize_L2(text_embeds)

    # One query at a time, to measure per-query latency
    num_queries = min(100, len(text_embeds))
    start = time.perf_counter()
    for i in range(num_queries):
        index.search(text_embeds[i:i + 1], 10)
    latency = (time.perf_counter() - start) / num_queries
    print(f"Average search time per query: {latency * 1000:.4f} ms")

    _, indices = index.search(text_embeds, 10)
    correct = (indices == np.arange(len(text_embeds))[:, None]).any(axis=1)
    print("Top-5 image rows for the first caption:", indices[0][:5].tolist())
    print(f"FAISS Recall@10: {correct.mean():.4f}")


if __name__ == "__main__":
    main()
